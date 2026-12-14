"""Run the five assessment questions and display the generated answers."""

from textwrap import fill

from assistant import answer

QUESTIONS = (
    "What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?",
    "Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?",
    "At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?",
    "What is the maximum sustained wind speed at which the X9 is certified to operate safely?",
    "Who is the current Chief Executive Officer of DJI Innovations?",
)


if __name__ == "__main__":
    for i, question in enumerate(QUESTIONS, 1):
        result = answer(question)
        print(fill(question, width=88, initial_indent=f"Q{i}  ", subsequent_indent="    "))
        print(fill(result["answer"], width=88, initial_indent="    ", subsequent_indent="    "))
        if result["sources"]:
            print("    Source: page", *result["sources"])
        print()
