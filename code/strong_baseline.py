# Install required packages
!pip install pandas numpy scikit-learn openai requests -q

from openai import OpenAI

"""API Configuration"""

OPENAI_API_KEY = "API-KEY"  #REPLACE FOR ACTUAL USE

client = OpenAI(api_key=OPENAI_API_KEY)

resp = client.responses.create(
    model="gpt-4o-mini",
    input="What is the latest SpaceX launch?",
    tools=[{"type": "web_search_preview"}],
)

print(resp.output_text)

FEW_SHOTS = """
You are a music search assistant.

You MUST ALWAYS answer with exactly 3 lines, each in the format:
Song Name | Artist(s) | Genre(s)

Rules:
- If a song has multiple artists, list them comma-separated.
- If a song has multiple genres, list them dash-separated.
- Do NOT include numbering or bullet points.
- Do NOT add explanations or extra text.
- Output ONLY the 3 result lines.

Below are examples:

Query: Song by Lady Gaga
Response:
Bad Romance | Lady Gaga | Pop / Dance-Pop
Shallow | Lady Gaga, Bradley Cooper | Soundtrack
Poker Face | Lady Gaga | Pop / Electro-Pop

Query: Song by Drake
Response:
God's Plan | Drake | Hip-Hop / R&B
Hotline Bling | Drake | Hip-Hop / R&B
One Dance | Drake, WizKid, Kyla | Hip-Hop

Your task: Given a new Query, return exactly 3 songs following the same format.
"""

def ask_music_model(query):
    full_prompt = FEW_SHOTS + f"\nQuery: {query}\nResponse:"

    resp = client.responses.create(
        model="gpt-4o-mini",
        input=full_prompt,
        tools=[{"type": "web_search_preview"}],
    )

    return resp.output_text

result = ask_music_model("I want songs by Billie Eilish")
print(result)