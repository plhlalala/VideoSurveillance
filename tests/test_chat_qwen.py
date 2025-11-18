# python -m tests.test_chat_qwen

import time
from utils.chat_qwen_omni import get_response, generate_messages

def test_get_response():
    video = "data/videos/shop.mp4"
    prompt = "What do you see in the video?"
    response, token_count = get_response(generate_messages(video, prompt))
    print("Response: \n", response)
    print("Token count: ", token_count)

if __name__ == "__main__":
    start_time = time.time()
    test_get_response()
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")