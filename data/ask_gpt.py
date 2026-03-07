import os
from openai import OpenAI
import config

# Initialize client
client = OpenAI(
    api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL,
)

def ask_gpt(question, model_name=None):
    model = model_name or config.OPENAI_MODEL_NAME
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": question
            }
        ]
    )
    return completion.choices[0].message.content

if __name__ == "__main__":
    question = input("Please enter your question: ")
    answer = ask_gpt(question)
    print("GPT answer:", answer) 