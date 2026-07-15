"""
Training curriculum bots for Pokemon TCG AI Battle Challenge.
Three progressive difficulty levels for agent training.

Phase 1: BasicBot - learns fundamental game mechanics (attach energy, attack, end turn)
Phase 2: IntermediateBot - learns tactical plays (draw, evolution, retreat, status awareness)
Phase 3: AdvancedBot - learns strategic depth (lethal calculations, setup, disruption)
"""

import random
from cg.api import (
    AreaType, Card, CardData, Observation, OptionType, PlayerState, Pokemon,
    SelectContext, to_observation_class, all_card_data
)


# Pre-load card data for speed
_card_data_cache = None

def _get_card_data():
    global _card_data_cache
    if _card_data_cache is None:
        _card_data_cache = {c.cardId: c for c in all_card_data()}
    return _card_data_cache


_name_to_card_cache = None

def _get_name_to_card():
    """CardData has no direct 'stage' field, only evolvesFrom (a name). This
    builds a name -> CardData lookup so we can walk the evolution chain."""
    global _name_to_card_cache
    if _name_to_card_cache is None:
        _name_to_card_cache = {}
        for c in _get_card_data().values():
            _name_to_card_cache.setdefault(c.name, c)
    return _name_to_card_cache


def _evolution_stage(card_data) -> int:
    """0 = Basic, 1 = Stage 1, 2 = Stage 2 (or higher), derived by walking
    evolvesFrom name-by-name. CardData has no stage1/stage2 field directly."""
    if card_data is None or not card_data.evolvesFrom:
        return 0
    stage = 0
    seen = set()
    current = card_data
    name_to_card = _get_name_to_card()
    while current is not None and current.evolvesFrom and current.name not in seen:
        seen.add(current.name)
        stage += 1
        current = name_to_card.get(current.evolvesFrom)
        if stage >= 2:
            break
    return stage


def _is_supporter(card_data: CardData) -> bool:
    """Check if card is a Supporter trainer."""
    from cg.api import CardType
    return card_data.cardType == CardType.SUPPORTER


def _is_item(card_data: CardData) -> bool:
    """Check if card is an Item trainer."""
    from cg.api import CardType
    return card_data.cardType == CardType.ITEM


def _is_stadium(card_data: CardData) -> bool:
    """Check if card is a Stadium card."""
    from cg.api import CardType
    return card_data.cardType == CardType.STADIUM


def _is_energy(card_data: CardData) -> bool:
    """Check if card is any energy card."""
    from cg.api import CardType
    return card_data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY)


def _is_pokemon(card_data: CardData) -> bool:
    """Check if card is a Pokemon."""
    from cg.api import CardType
    return card_data.cardType == CardType.POKEMON


def _count_energy_in_hand(obs: Observation, your_index: int) -> int:
    """Count energy cards in player's hand."""
    cards = _get_card_data()
    if obs.current.players[your_index].hand is None:
        return 0
    return sum(1 for card in obs.current.players[your_index].hand 
               if _is_energy(cards[card.id]))


def _get_active_pokemon(obs: Observation, your_index: int) -> Pokemon | None:
    """Get active pokemon or None if none/facedown."""
    active = obs.current.players[your_index].active
    if len(active) == 0:
        return None
    return active[0]


def _pokemon_can_attack(poke: Pokemon, attack_id: int, cards: dict) -> bool:
    """Check if pokemon has enough energy to use attack."""
    if poke is None:
        return False
    card_data = cards[poke.id]
    if card_data.attacks is None or attack_id not in card_data.attacks:
        return False
    return True


def _score_option_basic(option, obs: Observation, your_index: int, context: SelectContext) -> float:
    """Phase 1 scoring: very basic strategy."""
    from cg.api import EnergyType
    cards = _get_card_data()
    
    if context == SelectContext.MAIN:
        if option.type == OptionType.ATTACK:
            # Attacking is good
            return 10.0
        elif option.type == OptionType.ATTACH:
            # Attaching energy is good
            return 8.0
        elif option.type == OptionType.PLAY:
            # Playing cards from hand is okay
            return 5.0
        elif option.type == OptionType.EVOLVE:
            # Evolution is okay
            return 4.0
        elif option.type == OptionType.ABILITY:
            # Abilities are okay
            return 3.0
        elif option.type == OptionType.RETREAT:
            # Retreating is low priority
            return 1.0
        elif option.type == OptionType.END:
            # End turn is fallback
            return 0.0
    elif context == SelectContext.SETUP_ACTIVE_POKEMON:
        # Just pick any basic pokemon (prefer ones with HP)
        poke_id = option.cardId
        card = cards[poke_id]
        return float(card.hp or 0)
    elif context == SelectContext.SETUP_BENCH_POKEMON:
        # Prefer to set up bench with pokemon
        return random.random() * 2
    elif context in (SelectContext.TO_ACTIVE, SelectContext.TO_BENCH, SelectContext.TO_FIELD):
        # Prefer pokemon with higher HP
        if option.area == AreaType.HAND:
            card_data = cards.get(option.cardId)
            if card_data and _is_pokemon(card_data):
                return float(card_data.hp or 0)
        return 0.0
    
    return random.random()


def _score_option_intermediate(option, obs: Observation, your_index: int, context: SelectContext) -> float:
    """Phase 2 scoring: tactical awareness."""
    from cg.api import EnergyType
    cards = _get_card_data()
    state = obs.current
    your_player = state.players[your_index]
    active = _get_active_pokemon(obs, your_index)
    
    if context == SelectContext.MAIN:
        # Main phase priority
        if option.type == OptionType.ATTACK:
            # Attacking has highest priority
            return 100.0
        elif option.type == OptionType.ATTACH:
            # Attaching energy is important
            if active is None or len(active.energies) == 0:
                return 50.0  # Prioritize if no energy yet
            return 30.0
        elif option.type == OptionType.EVOLVE:
            # Evolution if active can evolve
            return 45.0
        elif option.type == OptionType.PLAY:
            # Play supporters if hand is large and not yet played this turn
            if not state.supporterPlayed and your_player.handCount > 6:
                return 40.0
            return 10.0
        elif option.type == OptionType.ABILITY:
            # Use abilities strategically
            return 35.0
        elif option.type == OptionType.RETREAT:
            # Retreat if active is low HP or has bad status
            if active is not None:
                if active.hp <= active.maxHp * 0.3:  # Low HP
                    return 25.0
                if your_player.poisoned or your_player.burned or your_player.asleep:  # Bad status
                    return 20.0
            return 5.0
        elif option.type == OptionType.END:
            # End turn as fallback
            return 0.0
    
    elif context == SelectContext.SETUP_ACTIVE_POKEMON:
        # Prefer basic pokemon with decent HP
        poke_id = option.cardId
        card = cards.get(poke_id)
        if card:
            return float(card.hp or 0) * 1.5  # Prefer high HP basics
        return 0.0
    
    elif context == SelectContext.SETUP_BENCH_POKEMON:
        # Try to set up bench with stage1/stage2 pokemon
        poke_id = option.cardId
        card = cards.get(poke_id)
        if card:
            stage = _evolution_stage(card)
            if stage >= 2:
                return 30.0
            elif stage == 1:
                return 20.0
            else:
                return 10.0
        return 0.0
    
    elif context in (SelectContext.TO_ACTIVE, SelectContext.TO_BENCH, SelectContext.TO_FIELD):
        if option.area == AreaType.HAND:
            card_data = cards.get(option.cardId)
            if card_data and _is_pokemon(card_data):
                # Prefer stage evolutions and higher HP
                score = float(card_data.hp or 0)
                stage = _evolution_stage(card_data)
                if stage >= 2:
                    score += 50
                elif stage == 1:
                    score += 30
                return score
        return 0.0
    
    elif context == SelectContext.SWITCH:
        # Prefer benched pokemon with higher HP
        if option.area == AreaType.BENCH:
            poke_data = cards.get(option.cardId)
            if poke_data:
                return float(poke_data.hp or 0)
        return 0.0
    
    elif context in (SelectContext.TO_HAND, SelectContext.TO_DECK):
        # Generally want to keep supporters/draw in hand, discard energy
        if option.area == AreaType.HAND:
            card_data = cards.get(option.cardId)
            if card_data and _is_energy(card_data):
                return 10.0  # Okay to move energy
            elif card_data and _is_supporter(card_data):
                return 5.0  # Don't want to move supporters
        return 0.0
    
    elif context == SelectContext.DISCARD:
        # Prefer to discard energy over trainers
        if option.area == AreaType.HAND:
            card_data = cards.get(option.cardId)
            if card_data:
                if _is_energy(card_data):
                    return 20.0
                elif _is_item(card_data):
                    return 10.0
                else:
                    return 5.0
        return 0.0
    
    return random.random()


def _score_option_advanced(option, obs: Observation, your_index: int, context: SelectContext) -> float:
    """Phase 3 scoring: strategic depth with lethal calculations and setup."""
    from cg.api import EnergyType
    cards = _get_card_data()
    state = obs.current
    your_player = state.players[your_index]
    opponent_player = state.players[1 - your_index]
    active = _get_active_pokemon(obs, your_index)
    opp_active = _get_active_pokemon(obs, 1 - your_index)
    
    if context == SelectContext.MAIN:
        # Strategic main phase
        if option.type == OptionType.ATTACK:
            # Check for lethal or significant damage
            score = 100.0
            
            # Bonus for lethal
            if opp_active is not None and option.attackId is not None:
                attack_data = cards.get(opp_active.id)
                if attack_data and option.attackId < len(attack_data.attacks or []):
                    # Simple lethal check: if opponent has low HP
                    if opp_active.hp <= 100:  # Rough threshold for lethal
                        score += 50.0
            
            return score
        
        elif option.type == OptionType.ATTACH:
            # Attach energy with priority if setting up lethal
            score = 40.0
            if active is None or len(active.energies) == 0:
                score += 20.0  # First energy is important
            
            # Bonus if active is ready to attack
            if active is not None:
                card_data = cards.get(active.id)
                if card_data and card_data.attacks:
                    # If we're close to being able to attack, prioritize energy
                    score += 30.0
            
            return score
        
        elif option.type == OptionType.EVOLVE:
            # Smart evolution - evolve if it upgrades to a better attacker
            score = 50.0
            if option.area == AreaType.HAND and option.inPlayArea == AreaType.ACTIVE:
                # Evolution on active is usually good
                score += 20.0
            elif option.area == AreaType.HAND and option.inPlayArea == AreaType.BENCH:
                # Evolution on bench for setup
                score += 10.0
            return score
        
        elif option.type == OptionType.PLAY:
            # Smart play - prioritize draw when hand is small, disruption when opponent is strong
            score = 15.0
            
            if option.area == AreaType.HAND and not state.supporterPlayed:
                card_data = cards.get(option.cardId)
                if card_data and _is_supporter(card_data):
                    # Draw supporters are valuable when hand is low
                    if your_player.handCount <= 4:
                        score += 30.0
                    elif your_player.handCount <= 6:
                        score += 15.0
                    
                    # Disruption supporters are good when opponent is threatening
                    if opponent_player.benchMax > 0 and len(opponent_player.bench) > 2:
                        score += 10.0  # Opponent has strong bench setup
            
            return score
        
        elif option.type == OptionType.ABILITY:
            # Use abilities to set up or disrupt
            score = 40.0
            
            # Abilities that draw are valuable
            if your_player.handCount <= 4:
                score += 20.0
            
            return score
        
        elif option.type == OptionType.RETREAT:
            # Retreat strategically to avoid damage or set up
            score = 5.0
            
            if active is not None:
                # High priority if active is about to be KO'd
                if active.hp <= 80:  # Low HP threshold
                    score += 30.0
                
                # High priority if active has bad status
                if your_player.poisoned or your_player.burned or your_player.asleep:
                    score += 20.0
                
                # Benched pokemon waiting to attack is a good swap target
                if len(your_player.bench) > 0:
                    bench_pokemon = your_player.bench[0]  # Simple heuristic
                    bench_hp = cards.get(bench_pokemon.id).hp if bench_pokemon.id in cards else 0
                    if bench_hp > active.hp:
                        score += 15.0
            
            return score
        
        elif option.type == OptionType.END:
            # End turn only if nothing better to do
            return 0.0
    
    elif context == SelectContext.SETUP_ACTIVE_POKEMON:
        # Prefer balanced basic pokemon
        poke_id = option.cardId
        card = cards.get(poke_id)
        if card:
            score = float(card.hp or 0) * 1.2
            # Prefer attacking basics over defensive ones
            if card.attacks:
                score += len(card.attacks) * 10
            return score
        return 0.0
    
    elif context == SelectContext.SETUP_BENCH_POKEMON:
        # Strategically set up bench with evolution lines
        poke_id = option.cardId
        card = cards.get(poke_id)
        if card:
            stage = _evolution_stage(card)
            if stage >= 2:
                return 40.0  # Stage 2 gives long-term setup
            elif stage == 1:
                return 25.0  # Stage 1 is decent setup
            else:
                return 15.0  # Basic as backup
        return 0.0
    
    elif context in (SelectContext.TO_ACTIVE, SelectContext.TO_BENCH, SelectContext.TO_FIELD):
        if option.area == AreaType.HAND:
            card_data = cards.get(option.cardId)
            if card_data and _is_pokemon(card_data):
                score = float(card_data.hp or 0) * 1.1
                stage = _evolution_stage(card_data)
                if stage >= 2:
                    score += 60
                elif stage == 1:
                    score += 40
                # Bonus for attacking types
                if card_data.attacks:
                    score += 20
                return score
        return 0.0
    
    elif context == SelectContext.SWITCH:
        # Switch to best bench pokemon for situation
        if option.area == AreaType.BENCH:
            poke_data = cards.get(option.cardId)
            if poke_data:
                score = float(poke_data.hp or 0) * 1.2
                # Prefer well-energized bench pokemon
                if option.index < len(your_player.bench):
                    bench_poke = your_player.bench[option.index]
                    score += len(bench_poke.energies) * 5
                return score
        return 0.0
    
    elif context in (SelectContext.TO_HAND, SelectContext.TO_DECK):
        # Prefer to keep useful cards in hand
        if option.area == AreaType.HAND:
            card_data = cards.get(option.cardId)
            if card_data:
                if _is_supporter(card_data):
                    return 3.0  # Low score - don't want to move these
                elif _is_energy(card_data):
                    return 20.0  # Okay to move energy
                elif _is_item(card_data):
                    return 10.0
        return 0.0
    
    elif context == SelectContext.DISCARD:
        # Strategic discard - prefer energy and basic items
        if option.area == AreaType.HAND:
            card_data = cards.get(option.cardId)
            if card_data:
                if _is_energy(card_data):
                    return 25.0
                elif _is_item(card_data):
                    return 15.0
                elif _is_stadium(card_data):
                    return 12.0
                else:
                    return 5.0  # Don't want to discard pokemon/supporters
        return 0.0
    
    elif context == SelectContext.DAMAGE:
        # Damage opponent pokemon - prefer to finish off weakened pokemon
        if option.area in (AreaType.ACTIVE, AreaType.BENCH):
            score = 10.0
            # Higher priority to damage active pokemon
            if option.area == AreaType.ACTIVE:
                score += 5.0
            return score
    
    return random.random()


def _select_options(options: list, obs: Observation, your_index: int, 
                   context: SelectContext, select_count: int, 
                   scoring_fn) -> list[int]:
    """Generic option selection that scores and returns top options."""
    scores = []
    for i, option in enumerate(options):
        score = scoring_fn(option, obs, your_index, context)
        scores.append((i, score))
    
    # Sort by score descending
    scores.sort(key=lambda x: x[1], reverse=True)
    
    # Return top select_count indices
    return [scores[i][0] for i in range(min(select_count, len(scores)))]


def _agent_impl(obs_dict: dict, scoring_fn) -> list[int]:
    """Generic agent implementation."""
    obs = to_observation_class(obs_dict)
    
    # Deck selection phase
    if obs.select is None or obs.current is None:
        # Return default deck (60 cards)
        # In real usage, replace with your actual deck
        deck = list(range(0, 60))  # Placeholder - replace with real deck
        return deck
    
    state = obs.current
    your_index = state.yourIndex
    select_data = obs.select
    
    min_count = select_data.minCount
    max_count = select_data.maxCount
    options = select_data.option
    context = select_data.context
    
    if len(options) == 0:
        # No options available, shouldn't happen
        return []
    
    # Special case: forced yes/no
    if context in (SelectContext.IS_FIRST, SelectContext.MULLIGAN, SelectContext.ACTIVATE, 
                   SelectContext.FIRST_EFFECT, SelectContext.MORE_DEVOLVE, SelectContext.COIN_HEAD):
        if max_count == 1 and len(options) >= 1:
            # YES has higher priority for most decisions
            for i, opt in enumerate(options):
                if opt.type == OptionType.YES:
                    return [i]
            # Fallback to first option
            return [0]
    
    # General selection
    selected = _select_options(options, obs, your_index, context, max_count, scoring_fn)
    
    # Handle min_count constraint
    if len(selected) < min_count:
        # Need to select more - pad with random options
        available = list(range(len(options)))
        for idx in selected:
            available.remove(idx)
        if available:
            selected.extend(random.sample(available, min(len(available), min_count - len(selected))))
    
    # Ensure we have exactly the right count
    selected = selected[:max_count]
    
    return selected


# ============================================================================
# PUBLIC AGENT FUNCTIONS
# ============================================================================

def agent_basic(obs_dict: dict) -> list[int]:
    """Phase 1: Basic bot - learns fundamental mechanics."""
    return _agent_impl(obs_dict, _score_option_basic)


def agent_intermediate(obs_dict: dict) -> list[int]:
    """Phase 2: Intermediate bot - learns tactical plays."""
    return _agent_impl(obs_dict, _score_option_intermediate)


def agent_advanced(obs_dict: dict) -> list[int]:
    """Phase 3: Advanced bot - learns strategic depth."""
    return _agent_impl(obs_dict, _score_option_advanced)


# Aliases for convenience
agent = agent_basic  # Default to basic for testing
BasicBot = agent_basic
IntermediateBot = agent_intermediate
AdvancedBot = agent_advanced