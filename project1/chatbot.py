import re

# ─────────────────────────────────────────────
#  Rule definitions
#  Each rule is a dict with:
#    "patterns" : list of regex strings (case-insensitive)
#    "responses": list of possible replies (one is chosen round-robin)
# ─────────────────────────────────────────────
RULES = [
    {
        "patterns": [r"\bhello\b", r"\bhi\b", r"\bhey\b", r"\bgreetings\b"],
        "responses": [
            "Hello! How can I help you today?",
            "Hey there! What can I do for you?",
            "Hi! Nice to meet you. How can I assist?"
        ]
    },
    {
        "patterns": [r"\bhow are you\b", r"\bhow do you do\b", r"\bare you (ok|okay|good|fine)\b"],
        "responses": [
            "I'm just a bot, but I'm doing great! Thanks for asking. 😊",
            "All systems running smoothly! How about you?",
            "I'm functioning perfectly. What can I help you with?"
        ]
    },
    {
        "patterns": [r"\bwhat('s| is) your name\b", r"\bwho are you\b"],
        "responses": [
            "I'm RuleBot, your rule-based assistant!",
            "My name is RuleBot. I answer using predefined rules."
        ]
    },
    {
        "patterns": [r"\bwhat can you do\b", r"\bhelp\b", r"\bcommands\b", r"\bfeatures\b"],
        "responses": [
            (
                "Here's what I can chat about:\n"
                "  • Greetings & small talk\n"
                "  • Time & date\n"
                "  • Jokes\n"
                "  • Basic math (e.g. '5 + 3')\n"
                "  • Weather info (demo)\n"
                "  • Farewells\n"
                "Just type naturally and I'll do my best!"
            )
        ]
    },
    {
        "patterns": [r"\btime\b", r"\bwhat time is it\b", r"\bcurrent time\b"],
        "responses": ["__TIME__"]          # handled dynamically
    },
    {
        "patterns": [r"\bdate\b", r"\btoday\b", r"\bwhat('s| is) the date\b"],
        "responses": ["__DATE__"]          # handled dynamically
    },
    {
        "patterns": [r"\bjoke\b", r"\bfunny\b", r"\bmake me laugh\b", r"\btell me a joke\b"],
        "responses": [
            "Why don't scientists trust atoms? Because they make up everything! 😄",
            "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads. 🍫",
            "Why do programmers prefer dark mode? Because light attracts bugs! 🐛",
            "How many programmers does it take to change a light bulb? None — that's a hardware problem. 💡"
        ]
    },
    {
        "patterns": [r"\bweather\b", r"\btemperature\b", r"\bforecast\b"],
        "responses": [
            "I don't have live weather data, but you can check https://weather.com for the latest forecast!",
            "For real-time weather, try asking a voice assistant or visiting a weather site. ☀️🌧️"
        ]
    },
    {
        "patterns": [r"\bthank(s| you)\b", r"\bthx\b", r"\bthanks a lot\b"],
        "responses": [
            "You're welcome! 😊",
            "Happy to help!",
            "Anytime! Let me know if you need anything else."
        ]
    },
    {
        "patterns": [r"\b(bye|goodbye|see you|see ya|later|cya)\b"],
        "responses": [
            "Goodbye! Have a great day! 👋",
            "See you later! Take care! 😊",
            "Bye! Come back anytime you need help."
        ]
    },
    {
        "patterns": [r"\bsorry\b", r"\bmy bad\b", r"\bapologi(ze|es)\b"],
        "responses": [
            "No worries at all!",
            "That's totally fine! How can I help you?"
        ]
    },
    {
        "patterns": [r"\bwhat('s| is) (your )?age\b", r"\bhow old are you\b"],
        "responses": [
            "I was born the moment this script ran, so I'm brand new! 🎉",
            "Age is just a number — I'm timeless code. 😄"
        ]
    },
]

# ─────────────────────────────────────────────
#  Response index tracker (round-robin per rule)
# ─────────────────────────────────────────────
_response_index = [0] * len(RULES)


def _handle_dynamic(token: str) -> str:
    """Resolve special dynamic tokens like __TIME__ and __DATE__."""
    from datetime import datetime
    now = datetime.now()
    if token == "__TIME__":
        return f"The current time is {now.strftime('%I:%M %p')}."
    if token == "__DATE__":
        return f"Today is {now.strftime('%A, %B %d, %Y')}."
    return token


def _try_math(text: str) -> str | None:
    """Attempt to evaluate a simple arithmetic expression in the input."""
    # Match expressions like "5 + 3", "12 * 4", "100 / 5", "9 - 7"
    match = re.search(r"(\d+(\.\d+)?)\s*([+\-*/])\s*(\d+(\.\d+)?)", text)
    if match:
        a, _, op, b, _ = match.groups()
        a, b = float(a), float(b)
        if op == "+":
            result = a + b
        elif op == "-":
            result = a - b
        elif op == "*":
            result = a * b
        elif op == "/":
            if b == 0:
                return "Oops! Division by zero isn't allowed. 😬"
            result = a / b
        # Format: drop .0 for whole numbers
        result_str = int(result) if result == int(result) else result
        return f"The answer is {result_str}. 🧮"
    return None


def get_response(user_input: str) -> str:
    """
    Match user_input against all rules and return the appropriate response.
    Falls back to a default message if no rule matches.
    """
    text = user_input.strip().lower()

    # ── Math check first ──
    math_result = _try_math(text)
    if math_result:
        return math_result

    # ── Pattern matching ──
    for idx, rule in enumerate(RULES):
        for pattern in rule["patterns"]:
            if re.search(pattern, text, re.IGNORECASE):
                responses = rule["responses"]
                response = responses[_response_index[idx] % len(responses)]
                _response_index[idx] += 1
                return _handle_dynamic(response)

    # ── Default fallback ──
    return (
        "Hmm, I'm not sure how to answer that. 🤔\n"
        "Try typing 'help' to see what I can do!"
    )


# ─────────────────────────────────────────────
#  CLI loop
# ─────────────────────────────────────────────
def main():
    print("=" * 50)
    print("       Welcome to RuleBot 🤖")
    print("  Type 'help' for options | 'quit' to exit")
    print("=" * 50)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nRuleBot: Goodbye! 👋")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "q"}:
            print("RuleBot: Goodbye! Have a great day! 👋")
            break

        response = get_response(user_input)
        print(f"RuleBot: {response}")


if __name__ == "__main__":
    main()
