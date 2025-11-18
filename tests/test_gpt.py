from openai import OpenAI
client = OpenAI(
    api_key="sk-WrU7o58pE2wWQ40HEmTdMqPPm4SdUyj0Td6NIeXC8m4jzSKj",
    base_url="https://api.chatanywhere.tech/v1")

response = client.responses.create(
    model="gpt-4o-mini",
    input="What is the capital of France?"
)

print(response.output_text)