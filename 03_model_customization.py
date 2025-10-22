"""
Model Customization Demo
========================
This script demonstrates how to customize and specialize Ollama models using:
1. Modelfiles - customize system prompts and parameters
2. Creating specialized models from base models
3. Fine-tuning with example conversations
"""

import ollama
import tempfile
import os


def demo_custom_modelfile():
    """Create a custom model using a Modelfile"""
    print("="*60)
    print("DEMO 1: Creating Custom Model with Modelfile")
    print("="*60)

    modelfile = """
# Base model
FROM llama3.2

# Set custom parameters
PARAMETER temperature 0.8
PARAMETER top_p 0.9
PARAMETER top_k 40

# Set a custom system message
SYSTEM You are a helpful Python programming assistant. You specialize in explaining Python concepts clearly and providing practical code examples. Always format code with proper syntax highlighting and include comments.
"""

    print("\nModelfile content:")
    print(modelfile)

    try:
        print("\nCreating custom model 'python-helper'...")
        ollama.create(model='python-helper', modelfile=modelfile)
        print("Model created successfully!")

        # Test the custom model
        print("\n" + "-"*60)
        print("Testing the custom model:")
        print("-"*60)

        response = ollama.generate(
            model='python-helper',
            prompt='Explain list comprehension in Python'
        )

        print(f"\nResponse:\n{response['response']}")

    except Exception as e:
        print(f"Error: {e}")


def demo_specialized_assistant():
    """Create a specialized domain assistant"""
    print("\n" + "="*60)
    print("DEMO 2: Creating Domain-Specific Assistant")
    print("="*60)

    modelfile = """
# Base model
FROM llama3.2

# Temperature for more focused responses
PARAMETER temperature 0.7

# System prompt for machine learning tutor
SYSTEM You are an expert machine learning tutor. Your role is to:
- Explain ML concepts in simple, accessible terms
- Use analogies when helpful
- Provide practical examples
- Guide students to understand the intuition behind algorithms
- Always mention when to use different techniques in practice

When answering questions:
1. Start with a simple explanation
2. Provide an analogy if relevant
3. Give a practical example
4. Mention real-world applications
"""

    print("\nCreating specialized ML tutor model...")
    print(modelfile)

    try:
        ollama.create(model='ml-tutor', modelfile=modelfile)
        print("\nModel 'ml-tutor' created successfully!")

        # Test the specialized model
        print("\n" + "-"*60)
        print("Testing ML Tutor:")
        print("-"*60)

        questions = [
            "What is overfitting?",
            "Explain gradient descent"
        ]

        for question in questions:
            print(f"\nQuestion: {question}")
            print("-" * 40)

            response = ollama.generate(
                model='ml-tutor',
                prompt=question
            )

            print(f"Answer:\n{response['response']}")

            if question != questions[-1]:
                input("\nPress Enter for next question...")

    except Exception as e:
        print(f"Error: {e}")


def demo_few_shot_model():
    """Create a model with few-shot examples"""
    print("\n" + "="*60)
    print("DEMO 3: Model with Few-Shot Examples")
    print("="*60)

    modelfile = """
# Base model
FROM llama3.2

# Lower temperature for more consistent formatting
PARAMETER temperature 0.3

# System prompt with examples
SYSTEM You are a code documenter. You write clear, concise docstrings for Python functions.

Format your docstrings as follows:

Example 1:
Function: def add(a, b): return a + b
Docstring:
\"\"\"
Add two numbers together.

Args:
    a: First number
    b: Second number

Returns:
    The sum of a and b
\"\"\"

Example 2:
Function: def find_max(numbers): return max(numbers)
Docstring:
\"\"\"
Find the maximum value in a list of numbers.

Args:
    numbers: List of numeric values

Returns:
    The largest number in the list
\"\"\"

Now write docstrings in this style for any function provided.
"""

    print("\nCreating model with few-shot examples...")

    try:
        ollama.create(model='doc-writer', modelfile=modelfile)
        print("Model 'doc-writer' created successfully!")

        # Test the model
        print("\n" + "-"*60)
        print("Testing Few-Shot Model:")
        print("-"*60)

        test_function = """
def calculate_average(numbers):
    return sum(numbers) / len(numbers)
"""

        print(f"\nFunction to document:\n{test_function}")
        print("\nGenerated docstring:")

        response = ollama.generate(
            model='doc-writer',
            prompt=f"Write a docstring for this function:\n{test_function}"
        )

        print(response['response'])

    except Exception as e:
        print(f"Error: {e}")


def demo_with_context_window():
    """Demonstrate adjusting context window size"""
    print("\n" + "="*60)
    print("DEMO 4: Customizing Context Window")
    print("="*60)

    modelfile = """
# Base model
FROM llama3.2

# Increase context window
PARAMETER num_ctx 4096

# System message
SYSTEM You are a helpful assistant with an extended context window for handling longer conversations and documents.
"""

    print("\nCreating model with larger context window...")

    try:
        ollama.create(model='large-context', modelfile=modelfile)
        print("Model 'large-context' created successfully!")

        print("\nThis model can now handle longer inputs and conversations.")
        print("Context window: 4096 tokens")

    except Exception as e:
        print(f"Error: {e}")


def demo_json_mode():
    """Create a model that outputs structured JSON"""
    print("\n" + "="*60)
    print("DEMO 5: Model with JSON Output Mode")
    print("="*60)

    modelfile = """
FROM llama3.2

PARAMETER temperature 0.2

SYSTEM You are a data extraction assistant. You always respond with valid JSON.
When extracting information, use clear field names and structure the data logically.
"""

    print("\nCreating JSON extraction model...")

    try:
        ollama.create(model='json-extractor', modelfile=modelfile)
        print("Model 'json-extractor' created successfully!")

        # Test with JSON format
        print("\n" + "-"*60)
        print("Testing JSON output:")
        print("-"*60)

        prompt = """Extract information from this text and return as JSON:

John Smith is a 30-year-old software engineer living in San Francisco.
He works at TechCorp and specializes in machine learning. His email is john@example.com.

Return JSON with fields: name, age, occupation, location, company, specialization, email"""

        print(f"\nPrompt:\n{prompt}\n")

        response = ollama.generate(
            model='json-extractor',
            prompt=prompt,
            format='json'  # This enforces JSON output
        )

        print("Response (JSON):")
        print(response['response'])

    except Exception as e:
        print(f"Error: {e}")


def list_custom_models():
    """List all custom models created"""
    print("\n" + "="*60)
    print("Your Custom Models")
    print("="*60)

    try:
        models = ollama.list()
        custom_models = [
            m for m in models['models']
            if any(name in m['name'] for name in ['python-helper', 'ml-tutor', 'doc-writer', 'large-context', 'json-extractor'])
        ]

        if custom_models:
            print(f"\nFound {len(custom_models)} custom model(s):")
            for model in custom_models:
                print(f"  - {model['name']}")
        else:
            print("\nNo custom models found.")

    except Exception as e:
        print(f"Error: {e}")


def cleanup_models():
    """Remove custom models created in demos"""
    print("\n" + "="*60)
    print("Cleanup Custom Models")
    print("="*60)

    custom_model_names = [
        'python-helper',
        'ml-tutor',
        'doc-writer',
        'large-context',
        'json-extractor'
    ]

    print("\nRemoving custom models...")
    for model_name in custom_model_names:
        try:
            ollama.delete(model_name)
            print(f"  Deleted: {model_name}")
        except Exception as e:
            print(f"  {model_name}: {e}")


def main():
    import sys

    print("="*60)
    print("OLLAMA MODEL CUSTOMIZATION DEMOS")
    print("="*60)

    if len(sys.argv) > 1:
        if sys.argv[1] == "list":
            list_custom_models()
            return
        elif sys.argv[1] == "cleanup":
            cleanup_models()
            return

    print("\nThis demo will create several custom Ollama models.")
    print("Each demonstrates different customization techniques.")

    try:
        demo_custom_modelfile()
        input("\nPress Enter to continue to next demo...")

        demo_specialized_assistant()
        input("\nPress Enter to continue to next demo...")

        demo_few_shot_model()
        input("\nPress Enter to continue to next demo...")

        demo_with_context_window()
        input("\nPress Enter to continue to next demo...")

        demo_json_mode()

        print("\n" + "="*60)
        print("All demos completed!")
        print("="*60)

        list_custom_models()

        print("\nTo clean up these models, run:")
        print("  python 03_model_customization.py cleanup")

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")


if __name__ == "__main__":
    main()
