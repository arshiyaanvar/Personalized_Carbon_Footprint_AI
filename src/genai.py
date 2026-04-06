from groq import Groq

client = Groq(
    api_key="<Your-Groq-API-Key>"
)


def generate_tips(user_data, emission):

    prompt = f"""
You are an AI that gives personalized carbon footprint reduction tips.

User lifestyle:
{user_data}

Predicted carbon emission: {emission}

Give 5 personalized tips to reduce carbon footprint.
Tips must match the lifestyle.
"""

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # ✅ NEW MODEL
        messages=[
            {"role": "user", "content": prompt}
        ],
    )

    return completion.choices[0].message.content