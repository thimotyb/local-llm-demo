"""
Basic Ollama Demo
=================
This script demonstrates basic usage of Ollama with Python.
It shows how to:
1. Check available models
2. Generate text completions
3. Have streaming conversations
4. Use chat format with history
"""

import ollama
import json


def demo_list_models():
    """List all available models in Ollama"""
    print("\n" + "="*60)
    print("DEMO 1: Listing Available Models")
    print("="*60)

    try:
        models = ollama.list()
        print(f"\nFound {len(models['models'])} model(s):")
        for model in models['models']:
            print(f"  - {model['name']} (size: {model['size'] / 1e9:.2f} GB)")
    except Exception as e:
        print(f"Error listing models: {e}")
        print("\nMake sure Ollama is running and you have pulled at least one model.")
        print("Run: ollama pull llama3.2")


def demo_simple_generation():
    """Simple text generation without streaming"""
    print("\n" + "="*60)
    print("DEMO 2: Simple Text Generation")
    print("="*60)

    prompt = "Explain what a large language model is in one sentence."
    print(f"\nPrompt: {prompt}")
    print("\nResponse:")

    try:
        response = ollama.generate(
            model='llama3.2',
            prompt=prompt
        )
        print(response['response'])
        print(f"\nTokens generated: {response['eval_count']}")
        print(f"Generation speed: {response['eval_count'] / response['eval_duration'] * 1e9:.2f} tokens/sec")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have pulled llama3.2: ollama pull llama3.2")


def demo_streaming_generation():
    """Streaming text generation for real-time output"""
    print("\n" + "="*60)
    print("DEMO 3: Streaming Text Generation")
    print("="*60)

    prompt = "Write a haiku about local AI models."
    print(f"\nPrompt: {prompt}")
    print("\nStreaming Response:")

    try:
        stream = ollama.generate(
            model='llama3.2',
            prompt=prompt,
            stream=True
        )

        for chunk in stream:
            print(chunk['response'], end='', flush=True)
        print()  # New line at the end
    except Exception as e:
        print(f"Error: {e}")


def demo_chat_conversation():
    """Chat format with conversation history"""
    print("\n" + "="*60)
    print("DEMO 4: Chat Conversation with History")
    print("="*60)

    messages = [
        {
            'role': 'user',
            'content': 'My name is Alice and I love Python programming.'
        }
    ]

    try:
        # First message
        print("\nUser: My name is Alice and I love Python programming.")
        response = ollama.chat(model='llama3.2', messages=messages)
        assistant_message = response['message']['content']
        print(f"Assistant: {assistant_message}")

        # Add assistant response to history
        messages.append(response['message'])

        # Second message - testing memory
        messages.append({
            'role': 'user',
            'content': 'What is my name and what do I like?'
        })

        print("\nUser: What is my name and what do I like?")
        response = ollama.chat(model='llama3.2', messages=messages)
        print(f"Assistant: {response['message']['content']}")

    except Exception as e:
        print(f"Error: {e}")


def demo_with_parameters():
    """Using different parameters to control generation"""
    print("\n" + "="*60)
    print("DEMO 5: Using Generation Parameters")
    print("="*60)

    prompt = "List three benefits of using local LLMs."

    print("\n--- With default parameters ---")
    print(f"Prompt: {prompt}\n")

    try:
        response = ollama.generate(
            model='llama3.2',
            prompt=prompt,
            options={
                'temperature': 0.7,
                'top_p': 0.9,
            }
        )
        print(response['response'])

        print("\n--- With low temperature (more deterministic) ---")
        response = ollama.generate(
            model='llama3.2',
            prompt=prompt,
            options={
                'temperature': 0.1,
                'top_p': 0.9,
            }
        )
        print(response['response'])

        print("\n--- With high temperature (more creative) ---")
        response = ollama.generate(
            model='llama3.2',
            prompt=prompt,
            options={
                'temperature': 1.5,
                'top_p': 0.9,
            }
        )
        print(response['response'])

    except Exception as e:
        print(f"Error: {e}")


def main():
    print("="*60)
    print("OLLAMA BASIC DEMOS")
    print("="*60)
    print("\nThis demo showcases basic Ollama functionality.")
    print("Press Ctrl+C at any time to exit.")

    try:
        demo_list_models()
        input("\nPress Enter to continue to next demo...")

        demo_simple_generation()
        input("\nPress Enter to continue to next demo...")

        demo_streaming_generation()
        input("\nPress Enter to continue to next demo...")

        demo_chat_conversation()
        input("\nPress Enter to continue to next demo...")

        demo_with_parameters()

        print("\n" + "="*60)
        print("All demos completed!")
        print("="*60)

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")


if __name__ == "__main__":
    main()
