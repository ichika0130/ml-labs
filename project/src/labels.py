"""Fixed label sets and the teacher prompt for the NPC dialogue project.

8 personalities x 10 player actions x 3 relationship levels = 240 combinations. The lists are
fixed before any data is generated; changing them means regenerating the dataset.
"""

PERSONALITIES = {
    "greedy": "cares mostly about money and profit",
    "cowardly": "easily frightened, avoids danger and conflict",
    "loyal": "faithful and dependable, values trust",
    "arrogant": "proud, looks down on others",
    "kind": "warm, generous and caring",
    "grumpy": "irritable and complaining, but not evil",
    "sarcastic": "mocking, dry, ironic humour",
    "fanatical": "zealous believer who sees everything through faith",
}

ACTIONS = {
    "gave_gift": "the player just gave the NPC a gift",
    "attacked": "the player just attacked the NPC",
    "stole": "the player was just caught stealing from the NPC",
    "completed_quest": "the player just completed the quest the NPC gave them",
    "failed_quest": "the player just came back having failed the NPC's quest",
    "insulted": "the player just insulted the NPC",
    "helped_in_fight": "the player just helped the NPC survive a fight",
    "lied": "the player was just caught lying to the NPC",
    "bought_item": "the player just bought something from the NPC",
    "ignored": "the player walked past the NPC without a word",
}

RELATIONSHIPS = {
    "hostile": "the NPC dislikes and distrusts the player",
    "neutral": "the NPC barely knows the player",
    "friendly": "the NPC likes and trusts the player",
}

# Short world description given to the teacher with every request (edit freely before generating).
SETTING = (
    "A grim dark-fantasy world: a crumbling kingdom after a long war, plague villages, "
    "muddy roads, mercenaries, a powerful church and old forest spirits. "
    "People speak plainly, a little archaic, no modern words."
)

SYSTEM_PROMPT = (
    "You write short in-character lines that a non-player character (NPC) says to the player "
    "in a dark-fantasy role-playing game. You only output JSON."
)

USER_TEMPLATE = (
    "World: {setting}\n\n"
    "NPC personality: {personality} ({personality_desc}).\n"
    "Relationship to the player: {relationship} ({relationship_desc}).\n"
    "What just happened: {action_desc}.\n\n"
    "Write {n} different lines this NPC says to the player right now, reacting to what just "
    "happened. Rules: spoken words only, no narration or stage directions, no character names, "
    "at most 30 words each, English, do not literally name the personality "
    "(show it, do not say \"I am {personality}\"). Make the lines varied.\n"
    'Return JSON: {{"lines": ["...", "..."]}}'
)


def combinations():
    return [(p, a, r) for p in PERSONALITIES for a in ACTIONS for r in RELATIONSHIPS]


def user_prompt(personality, action, relationship, n):
    return USER_TEMPLATE.format(setting=SETTING, personality=personality,
                                personality_desc=PERSONALITIES[personality],
                                relationship=relationship,
                                relationship_desc=RELATIONSHIPS[relationship],
                                action_desc=ACTIONS[action], n=n)
