import os
import sys
import glob
import math
import random
import re
import torch
import torch.nn
import torch.nn.functional
import torch.optim
import matplotlib.pyplot as plt # Added for visualization

# --- 1. Environment & Setup ---
from cg.api import (
    AreaType, Card, Observation, OptionType, PlayerState, Pokemon,
    SearchState, SelectContext, all_attack, all_card_data,
    search_begin, search_end, search_step, to_observation_class,
)
from cg.game import battle_start, battle_finish, battle_select

all_card = all_card_data()
card_table = {c.cardId:c for c in all_card}
card_count = max(all_card, key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1

num_words_encoder = 24
encoder_size = 22000
decoder_main_feature = 8
decoder_attack_offset = 14
decoder_card_offset = decoder_attack_offset + attack_count
decoder_size = decoder_card_offset + (1 + decoder_main_feature + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count

# CHANGED: Use a local relative folder path instead of Google Drive (/content/...)
DRIVE_SAVE_DIR = './pokemon_ai_models/omaturionndo_deck'
os.makedirs(DRIVE_SAVE_DIR, exist_ok=True)

# --- 2. Neural Network Architecture ---
class DecoderLayer(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_feedforward: int):
        super(DecoderLayer, self).__init__()
        self.attention = torch.nn.MultiheadAttention(d_model, num_heads)
        self.fc1 = torch.nn.Linear(d_model, d_feedforward)
        self.fc2 = torch.nn.Linear(d_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, encoder_out: torch.Tensor) -> torch.Tensor:
        y, _ = self.attention(x, encoder_out, encoder_out, need_weights=False)
        res = self.norm1(x + y)
        y = self.fc1(res)
        y = torch.nn.functional.relu(y)
        y = self.fc2(y)
        return self.norm2(res + y)

class MyModel(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_feedforward: int, num_layers_encoder: int, num_layers_decoder: int):
        super(MyModel, self).__init__()
        self.d_model = d_model
        self.encoder_bag = torch.nn.EmbeddingBag(encoder_size, d_model, mode="sum")
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model, num_heads, d_feedforward, 0)
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers_encoder, enable_nested_tensor=False)
        self.encoder_fc = torch.nn.Linear(d_model, 1)
        self.decoder_bag = torch.nn.EmbeddingBag(decoder_size, d_model, mode="sum")
        self.decoder = torch.nn.ModuleList()
        for _ in range(num_layers_decoder):
            self.decoder.append(DecoderLayer(d_model, num_heads, d_feedforward))
        self.decoder_fc = torch.nn.Linear(d_model, 1)

    def forward(self, index_encoder: torch.Tensor, value_encoder: torch.Tensor, offset_encoder: torch.Tensor, index_decoder: torch.Tensor, value_decoder: torch.Tensor, offset_decoder: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.encoder_bag(index_encoder, offset_encoder, value_encoder)
        v = v.reshape(-1, num_words_encoder, self.d_model).transpose(0, 1)
        batch_size = v.size(1)
        encoder_out = self.encoder(v)
        v = self.encoder_fc(encoder_out)
        v = torch.tanh(v.mean(0))

        p = self.decoder_bag(index_decoder, offset_decoder, value_decoder)
        p = p.reshape(batch_size, -1, self.d_model).transpose(0, 1)
        for layer in self.decoder:
            p = layer(p, encoder_out)
        p = self.decoder_fc(p)
        p = p.transpose(0, 1).view(batch_size, -1)
        p = torch.tanh(p)
        return (v, p)

class SparseVector:
    index: list[int]
    value: list[float]
    offset: list[int]
    pos: int
    def __init__(self):
        self.index = []
        self.value = []
        self.offset = []
        self.pos = 0
    def add(self, index: int, value: float | int | bool):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos + index)
            self.value.append(value)
    def add_pos(self, pos: int): self.pos += pos
    def add_single(self, value: float | int | bool):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos)
            self.value.append(value)
        self.pos += 1
    def word_start(self):
        self.offset.append(len(self.index))

def add_card(sv: SparseVector, card: Card | Pokemon | None):
    if card != None: sv.add(card.id, 1)
    sv.add_pos(card_count)

def add_cards(sv: SparseVector, cards: list[Card] | None, value: float):
    if cards != None:
        for card in cards: sv.add(card.id, value)
    sv.add_pos(card_count)

def add_pokemon(sv: SparseVector, poke: Pokemon | None):
    if poke == None:
        sv.add_single(1)
        sv.add_pos(1 + 3 * card_count)
    else:
        sv.add_single(0)
        sv.add_single(poke.hp / 400)
        add_card(sv, poke)
        add_cards(sv, poke.tools, 1.0)
        add_cards(sv, poke.energyCards, 0.5)

def add_player(sv: SparseVector, ps: PlayerState):
    sv.add_single(ps.deckCount / 60)
    sv.add_single(len(ps.discard) / 60)
    sv.add_single(ps.handCount / 8)
    sv.add_single(len(ps.bench) / 5)
    sv.add(len(ps.prize), 1)
    sv.add_pos(7)
    sv.add_single(ps.poisoned)
    sv.add_single(ps.burned)
    sv.add_single(ps.asleep)
    sv.add_single(ps.paralyzed)
    sv.add_single(ps.confused)
    add_cards(sv, ps.discard, 0.25)

def get_encoder_input(obs: Observation, your_deck: list[int]) -> SparseVector:
    your_index = obs.current.yourIndex
    state = obs.current
    sv = SparseVector()

    for i in range(2):
        ps = state.players[i ^ your_index]
        for j in range(8):
            sv.word_start()
            pos = sv.pos
            if j < len(ps.bench): add_pokemon(sv, ps.bench[j])
            else: add_pokemon(sv, None)
            if j != 7: sv.pos = pos

    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        if 0 < len(ps.active): add_pokemon(sv, ps.active[0])
        else: add_pokemon(sv, None)

    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        add_player(sv, ps)

    sv.word_start()
    add_cards(sv, state.players[your_index].hand, 0.25)
    sv.word_start()
    for id in your_deck: sv.add(id, 0.25)
    sv.add_pos(card_count)
    sv.word_start()
    add_cards(sv, state.stadium, 1.0)
    sv.word_start()
    sv.add_single(1)
    sv.add_single(state.turn / 10)
    sv.add_single(state.firstPlayer == your_index)
    return sv

def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK: return obs.select.deck[index]
        case AreaType.HAND: return ps.hand[index]
        case AreaType.DISCARD: return ps.discard[index]
        case AreaType.ACTIVE: return ps.active[index]
        case AreaType.BENCH: return ps.bench[index]
        case AreaType.PRIZE: return ps.prize[index]
        case AreaType.STADIUM: return obs.current.stadium[index]
        case AreaType.LOOKING: return obs.current.looking[index]
        case _: return None

def decoder_main(sv: SparseVector, feature_index: int, card: Card | Pokemon | None):
    if card != None: sv.add(decoder_card_offset + feature_index * card_count + card.id, 1)

def decoder_card_id(sv: SparseVector, context: SelectContext, card_id: int):
    sv.add(decoder_card_offset + (decoder_main_feature + context) * card_count + card_id, 1)

def decoder_card(sv: SparseVector, context: SelectContext, card: Card | Pokemon | None):
    if card != None: decoder_card_id(sv, context, card.id)

def get_decoder_input(obs: Observation, actions: list[list[int]]) -> SparseVector:
    sv = SparseVector()
    your_index = obs.current.yourIndex
    ps = obs.current.players[your_index]
    context = obs.select.context

    for action in actions:
        sv.word_start()
        if len(action) == 0:
            sv.add(0, 1)
            continue
        for i in action:
            o = obs.select.option[i]
            match o.type:
                case OptionType.END: sv.add(1, 1)
                case OptionType.YES: sv.add(2, 1)
                case OptionType.NO: sv.add(3, 1)
                case OptionType.SPECIAL_CONDITION: sv.add(4 + o.specialConditionType, 1)
                case OptionType.NUMBER: sv.add(9 + min(o.number, 4), 1)
                case OptionType.ATTACK: sv.add(decoder_attack_offset + o.attackId, 1)
                case OptionType.PLAY: decoder_main(sv, 0, ps.hand[o.index])
                case OptionType.ATTACH:
                    decoder_main(sv, 1, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.EVOLVE:
                    decoder_main(sv, 3, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.ABILITY: decoder_main(sv, 5, get_card(obs, o.area, o.index, your_index))
                case OptionType.DISCARD: decoder_main(sv, 6, get_card(obs, o.area, o.index, your_index))
                case OptionType.RETREAT: decoder_main(sv, 7, ps.active[0])
                case OptionType.CARD: decoder_card(sv, context, get_card(obs, o.area, o.index, o.playerIndex))
                case OptionType.TOOL_CARD:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.tools[o.toolIndex])
                case OptionType.ENERGY_CARD | OptionType.ENERGY:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.energyCards[o.energyIndex])
                case OptionType.SKILL: decoder_card_id(sv, context, o.cardId)
    return sv

def eval_nn(sv_enc: SparseVector, sv_dec:SparseVector, model: MyModel) -> tuple[float, list[float]]:
    device = next(model.parameters()).device
    value, policy = model(
        torch.tensor(sv_enc.index, dtype=torch.int32, device=device),
        torch.tensor(sv_enc.value, dtype=torch.float32, device=device),
        torch.tensor(sv_enc.offset, dtype=torch.int32, device=device),
        torch.tensor(sv_dec.index, dtype=torch.int32, device=device),
        torch.tensor(sv_dec.value, dtype=torch.float32, device=device),
        torch.tensor(sv_dec.offset, dtype=torch.int32, device=device))
    return (value.tolist()[0][0], policy.tolist()[0])

class LearnSample:
    def __init__(self, value: float, policy: list[float], sv_enc: SparseVector, sv_dec:SparseVector):
        self.value = value
        self.policy = policy
        self.sv_enc = sv_enc
        self.sv_dec = sv_dec

class Child:
    node: 'Node | None'
    select: list[int]
    prob: float
    def __init__(self, select: list[int], prob: float):
        self.node = None
        self.select = select
        self.prob = prob

class Node:
    value: float
    total: float
    visit: int
    parent: 'Node | None'
    children: list[Child]
    state: SearchState
    def __init__(self, parent: 'Node | None', state: SearchState):
        self.value = -2.0
        self.total = 0.0
        self.visit = 0
        self.parent = parent
        self.children = []
        self.state = state
    def backprop(self, value: float):
        self.total += value
        self.visit += 1
        if self.parent != None:
            self.parent.backprop(value)

# --- 3. MCTS & Exploration (Updated with Simulated Annealing parameters) ---
def create_node(parent: Node | None, search_state: SearchState, your_index: int, your_deck: list[int], model: MyModel) -> tuple[Node, LearnSample | None]:
    node = Node(parent, search_state)
    obs = search_state.observation
    state = obs.current
    if state.result >= 0:
        if state.result == 2: node.value = 0
        elif state.result == your_index: node.value = 1
        else: node.value = -1
        node.backprop(node.value)
        sample = None
    else:
        actions = []
        indices = list(range(obs.select.maxCount))
        for _ in range(64):
            actions.append(indices.copy())
            for i in range(len(indices)):
                index = len(indices) - i - 1
                if indices[index] < len(obs.select.option) - i - 1:
                    indices[index] += 1
                    for j in range(index+1, len(indices)):
                        indices[j] = indices[j - 1] + 1
                    break
            else: break

        sv_enc = get_encoder_input(obs, your_deck)
        sv_dec = get_decoder_input(obs, actions)
        value, policy = eval_nn(sv_enc, sv_dec, model)
        v = value
        if state.yourIndex != your_index: v = -v
        node.value = v
        node.backprop(v)

        sum = 0.0
        for i in range(len(policy)):
            p = math.exp(policy[i] * 10.0)
            node.children.append(Child(actions[i], p))
            sum += p
        for c in node.children: c.prob /= sum
        sample = LearnSample(value, policy, sv_enc, sv_dec)
    return (node, sample)

# MODIFIED: Accepts exploration_rate dynamically
def mcts_agent(obs_dict: dict, your_deck: list[int], model: MyModel, exploration_rate: float = 0.4) -> tuple[list[int], LearnSample]:
    obs = to_observation_class(obs_dict)
    your_index = obs.current.yourIndex
    state = obs.current
    ps = state.players[your_index]
    active = state.players[1 - your_index].active

    num_options = len(obs.select.option) if obs.select and obs.select.option else 1
    time_left = obs_dict.get("remainingOverageTime", 600)

    if num_options <= 2: base_count = 1
    elif num_options <= 5: base_count = 3
    else: base_count = 6

    if time_left > 400: dynamic_search_count = 12 if num_options > 5 else base_count
    elif time_left < 150: dynamic_search_count = min(base_count, 2)
    elif time_left < 50: dynamic_search_count = 1
    else: dynamic_search_count = base_count

    hidden_pool = your_deck.copy()

    for card in ps.hand:
        if card.id in hidden_pool: hidden_pool.remove(card.id)
    for card in ps.discard:
        if card.id in hidden_pool: hidden_pool.remove(card.id)

    def remove_pokemon_cards(poke_list):
        for poke in poke_list:
            if poke is not None:
                if poke.id in hidden_pool: hidden_pool.remove(poke.id)
                for tool in (poke.tools or []):
                    if tool.id in hidden_pool: hidden_pool.remove(tool.id)
                for energy in (poke.energyCards or []):
                    if energy.id in hidden_pool: hidden_pool.remove(energy.id)

    remove_pokemon_cards(ps.active)
    remove_pokemon_cards(ps.bench)

    for stadium in (state.stadium or []):
        if stadium.id in hidden_pool: hidden_pool.remove(stadium.id)

    needed_cards = ps.deckCount + len(ps.prize)
    if len(hidden_pool) < needed_cards:
        hidden_pool = your_deck.copy()

    counted_deck = random.sample(hidden_pool, ps.deckCount)
    remaining_pool = hidden_pool.copy()
    for cid in counted_deck:
        if cid in remaining_pool: remaining_pool.remove(cid)
    counted_prize = random.sample(remaining_pool, len(ps.prize))

    search_state = search_begin(
        obs,
        your_deck=counted_deck,
        your_prize=counted_prize,
        opponent_deck=[1072] * state.players[1 - your_index].deckCount,
        opponent_prize=[1] * len(state.players[1 - your_index].prize),
        opponent_hand=[1] * state.players[1 - your_index].handCount,
        opponent_active=[1072] if len(active) > 0 and active[0] == None else [])

    root, sample = create_node(None, search_state, your_index, your_deck, model)

    for _ in range(dynamic_search_count):
        current = root
        while True:
            value = -1e9
            # MODIFIED: Apply dynamic exploration rate instead of hardcoded 0.4
            c = exploration_rate * math.sqrt(current.visit)

            for child in current.children:
                visit = 0
                if child.node == None: v = current.total / current.visit
                else:
                    v = child.node.total / child.node.visit
                    visit = child.node.visit
                if current.state.observation.current.yourIndex != your_index: v = -v
                v += c * child.prob / (1 + visit)
                if value < v:
                    value = v
                    next = child

            if next.node == None:
                search_state = search_step(current.state.searchId, next.select)
                next.node, _ = create_node(current, search_state, your_index, your_deck, model)
                break
            else:
                current = next.node
                if current.state.observation.current.result >= 0:
                    current.backprop(current.value)
                    break

    max_child = None
    max_visit = -1
    min_value = 10
    for child in root.children:
        if child.node != None:
            if max_visit < child.node.visit:
                max_child = child
                max_visit = child.node.visit
            v = child.node.total / child.node.visit
            if min_value > v: min_value = v

    sample.value = root.total / root.visit

    for i in range(len(root.children)):
        child = root.children[i]
        v = sample.value
        if child.node == None: v = min_value - v - 0.03
        else: v = child.node.total / child.node.visit - v
        sample.policy[i] = max(-1.0, min(1.0, v))

    search_end()
    return (max_child.select, sample)

class LearnInput:
    index: list[int]
    value: list[float]
    offset: list[int]
    def __init__(self):
        self.index = []
        self.value = []
        self.offset = []
    def add(self, sv: SparseVector):
        count = len(self.index)
        self.index.extend(sv.index)
        self.value.extend(sv.value)
        for o in sv.offset:
            self.offset.append(o + count)

def random_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    return random.sample(list(range(len(obs.select.option))), obs.select.maxCount)

def get_win_reason(obs, result):
    # Result 2 means a Draw or Turn Limit Reached
    if result == 2:
        return "Turn Limit Reached / Draw"
        
    winner_index = result
    loser_index = 1 - result
    
    winner_state = obs["current"]["players"][winner_index]
    loser_state = obs["current"]["players"][loser_index]
    
    # 1. Check for Prize Card Win (Winner has 0 prizes left)
    if len(winner_state["prize"]) == 0:
        return "Took all Prize Cards"
        
    # 2. Check for Deck Out (Loser has 0 cards in deck)
    if loser_state["deckCount"] == 0:
        return "Opponent Decked Out"
        
    # 3. Check for Bench Out (Loser has no Active Pokemon left)
    # The simulator sometimes represents an empty active slot as an empty list or a list with 'None'
    if len(loser_state["active"]) == 0 or loser_state["active"][0] is None:
        return "Opponent Wiped Out (No Active Pokémon)"
        
    return "Other / Unknown"

# --- 4. Initialization & Device Setup ---
sample_deck = [149,149,149,149,
               93,93,93,93,
               89,89,89,89,
               90,90,90,90,
               100, 240, 45, 235,
               1086,1086,1086,1086,
               1152,1152,1152,1152,
               1094,1094,1094,1094,
               1097,1097, 1080,
               1175,1175, 1174,1174,
               1227,1227,1227,1227,
               1182,1182,1182,
               1211, 1184, 1191, 1213,
               1245,1245,1245,1245,
               1,1,1,1,1,1]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Current Device: {device}")

model = MyModel(128, 2, 256, 1, 1)
model = model.to(device)

model_files = glob.glob(f"{DRIVE_SAVE_DIR}/model*.pth")
latest_num = -1
latest_file = ""

for f in model_files:
    match = re.search(r'model(\d+)\.pth', f)
    if match:
        num = int(match.group(1))
        if num > latest_num:
            latest_num = num
            latest_file = f

if latest_num >= 0:
    model.load_state_dict(torch.load(latest_file, map_location=device))
    print(f"✅ Loaded recent brain memory ({latest_file})!")
    start_counter = latest_num + 1
else:
    print("🆕 No save data found. Starting fresh.")
    start_counter = 0

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss_fn_enc = torch.nn.HuberLoss(delta=0.2)
loss_fn_dec = torch.nn.HuberLoss(reduction="none", delta=0.1)


# --- 5. Main Training Loop with Simulated Annealing & Graphing ---

# Simulated Annealing Hyperparameters
TOTAL_GENERATIONS = 5
INITIAL_TEMPERATURE = 1.0  # High entropy/exploration at start
DECAY_RATE = 0.85          # Geometric decay rate

# History Tracking for Graph
history_entropy = []
history_winrate = []

for counter in range(TOTAL_GENERATIONS):
    current_save_num = start_counter + counter
    save_path = os.path.join(DRIVE_SAVE_DIR, f"model{current_save_num}.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\n💾 Saved generation {current_save_num} to Google Drive.")

    # Apply Simulated Annealing: Calculate current Temperature (Entropy)
    current_temp = INITIAL_TEMPERATURE * (DECAY_RATE ** counter)
    history_entropy.append(current_temp)

    sample_list:list[LearnSample] = []
    model.eval()
    
    with torch.inference_mode():
        # --- A. EVALUATION PHASE ---
        # During Evaluation, the agent exploits its knowledge (temperature extremely low)
        print(f"\n=======================================================")
        print(f"📊 GENERATION {current_save_num} - EVALUATION (T={current_temp:.3f})")
        print(f"=======================================================")
        
        results = [0, 0, 0] # Wins, Losses, Draws
        EVAL_GAMES = 50
        
        for i in range(EVAL_GAMES):
            obs, start_data = battle_start(sample_deck, sample_deck)
            if start_data.errorPlayer >= 0: raise ValueError("Deck error.")
            your_index = i % 2

            while True:
                if obs["current"]["result"] >= 0: break
                if obs["current"]["yourIndex"] == your_index:
                    selected, _ = mcts_agent(obs, sample_deck, model, exploration_rate=0.05) # Exploit for testing
                else:
                    selected = random_agent(obs)
                obs = battle_select(selected)

            battle_finish()
            result = obs["current"]["result"]
            turns_played = obs["current"]["turn"]
            
            # Safely grab remaining prizes for the evaluation stats
            prizes_remaining = len(obs["current"]["players"][your_index]["prize"])
            prizes_taken = 6 - prizes_remaining
            
            if result == 2: 
                results[2] += 1
                win_str = "DRAW"
            elif result == your_index: 
                results[0] += 1
                win_str = "W"
            else: 
                results[1] += 1
                win_str = "L"

            current_win_rate = 100 * results[0] / max(1, (results[0] + results[1]))
            
            # USER REQUESTED PRINT FORMAT
            print(f"Episode number: {i+1}")
            print(f"Win or loss (W/L): {win_str}")
            print(f"Taken sides (reward cards): {prizes_taken}")
            print(f"Win_rate: {current_win_rate:.1f}%")
            print(f"Opponent_bot_name: Random Agent")
            print(f"Turns till game over: {turns_played}")
            print("-" * 30)

        final_eval_winrate = 100 * results[0] / max(1, (results[0] + results[1]))
        history_winrate.append(final_eval_winrate)

        # --- B. TRAINING DATA COLLECTION PHASE (Self-Play) ---
        print(f"\n=======================================================")
        print(f"⚔️ GENERATION {current_save_num} - SELF-PLAY (T={current_temp:.3f})")
        print(f"=======================================================")
        
        TRAIN_GAMES = 100

        for i in range(TRAIN_GAMES):
            obs, _ = battle_start(sample_deck, sample_deck)
            samples:list[list[LearnSample]] = [[], []]

            while True:
                if obs["current"]["result"] >= 0: break
                # Agent plays against itself, using Current Temperature for Exploration
                selected, sample = mcts_agent(obs, sample_deck, model, exploration_rate=current_temp)
                samples[obs["current"]["yourIndex"]].append(sample)
                obs = battle_select(selected)

            battle_finish()
            result = obs["current"]["result"]
            turns_played = obs["current"]["turn"]
            
            # Print stats for Player 1 point of view during self play
            your_index = 0
            prizes_remaining = len(obs["current"]["players"][your_index]["prize"])
            prizes_taken = 6 - prizes_remaining

            win_reason = get_win_reason(obs, result)
            
            if result == 2: win_str = "DRAW"
            elif result == your_index: win_str = "W"
            else: win_str = "L"

            # USER REQUESTED PRINT FORMAT
            print(f"Episode number: {i+1}", end=", ")
            print(f"Win or loss (W/L): {win_str}", end=", ")
            print(f"Taken sides (reward cards): {prizes_taken}", end=", ")
            print(f"Win_rate: N/A (Self-Play)", end=", ")
            print(f"Win_reason: {win_reason}", end=", ")
            print(f"Opponent_bot_name: Self (Self-Play)", end=", ")
            print(f"Turns till game over: {turns_played}", end=", ")
            print("-" * 30)

            # Apply Temporal Difference Labels
            for p_idx in range(2):
                LAMBDA = 0.9
                value = 1.0 if p_idx == obs["current"]["result"] else -1.0
                for sample in reversed(samples[p_idx]):
                    label = (value + sample.value) * 0.5
                    value = value * LAMBDA + sample.value * (1.0 - LAMBDA)
                    sample.value = label
                    sample_list.append(sample)

    # --- C. ACTUAL TRAINING (Weight Updates) ---
    print(f"\n🏋️ Training Start (Updating Weights)...")
    model.train()
    random.shuffle(sample_list)
    BATCH_SIZE = 128
    batch_count = len(sample_list) // BATCH_SIZE

    for i in range(batch_count):
        input_enc = LearnInput()
        input_dec = LearnInput()
        mask = []
        label_enc = []
        label_dec = []
        start = BATCH_SIZE * i

        for j in range(start, start + BATCH_SIZE):
            sample = sample_list[j]
            input_enc.add(sample.sv_enc)
            input_dec.add(sample.sv_dec)
            label_enc.append(sample.value)
            label_dec.extend(sample.policy)

            for _ in range(len(sample.policy)): mask.append(1.0)
            for _ in range(64 - len(sample.policy)):
                mask.append(0.0)
                label_dec.append(0.0)
                input_dec.offset.append(len(input_dec.index))

        mask_tensor = torch.tensor(mask, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        label_tensor_enc = torch.tensor(label_enc, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)
        label_tensor_dec = torch.tensor(label_dec, dtype=torch.float32, device=device).view(BATCH_SIZE, -1)

        optimizer.zero_grad()

        out_enc, out_dec = model(
            torch.tensor(input_enc.index, dtype=torch.int32, device=device),
            torch.tensor(input_enc.value, dtype=torch.float32, device=device),
            torch.tensor(input_enc.offset, dtype=torch.int32, device=device),
            torch.tensor(input_dec.index, dtype=torch.int32, device=device),
            torch.tensor(input_dec.value, dtype=torch.float32, device=device),
            torch.tensor(input_dec.offset, dtype=torch.int32, device=device))

        loss_enc = loss_fn_enc(out_enc, label_tensor_enc)
        loss_dec = loss_fn_dec(out_dec, label_tensor_dec)
        loss_dec = loss_dec * mask_tensor
        loss_dec = loss_dec.sum() / float(BATCH_SIZE)
        loss = loss_enc + loss_dec

        loss.backward()
        optimizer.step()

    print("✅ Training Finish.")

# --- 6. Visualizing Simulated Annealing (Entropy vs Reward) ---
print("\n📊 Generating Simulated Annealing Performance Graph...")

plt.figure(figsize=(10, 6))

ax1 = plt.gca()
ax2 = ax1.twinx()

# Plot Entropy on left Y-axis
ax1.plot(range(1, len(history_entropy)+1), history_entropy, 'b-o', linewidth=2, label='Exploration Rate (Entropy)')
ax1.set_xlabel('Generation (Training Epochs)', fontsize=12)
ax1.set_ylabel('Exploration Rate (T)', color='b', fontsize=12)
ax1.tick_params(axis='y', labelcolor='b')
ax1.set_ylim(0, max(history_entropy) * 1.1)

# Plot Win Rate on right Y-axis
ax2.plot(range(1, len(history_winrate)+1), history_winrate, 'r-s', linewidth=2, label='Eval Win Rate (%)')
ax2.set_ylabel('Win Rate vs Random Agent (%)', color='r', fontsize=12)
ax2.tick_params(axis='y', labelcolor='r')
ax2.set_ylim(0, 105)

plt.title('Agent Performance: Simulated Annealing Decay vs. Win Rate', fontsize=14, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.6)

# CHANGED: Save the graph as an image locally so you don't lose it when the window closes
plt.savefig(os.path.join(DRIVE_SAVE_DIR, 'training_graph.png'))
plt.show()