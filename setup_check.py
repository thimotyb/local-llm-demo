"""
Setup Verification Script
=========================
This script checks if your environment is properly configured for the demos.
"""

import sys
import subprocess


def check_python_version():
    """Check Python version"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  ✗ Python {version.major}.{version.minor}.{version.micro}")
        print("    Python 3.8 or higher is required")
        return False


def check_ollama_installed():
    """Check if Ollama is installed"""
    print("\nChecking Ollama installation...")
    try:
        result = subprocess.run(
            ['ollama', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version = result.stdout.strip()
            print(f"  ✓ Ollama is installed: {version}")
            return True
        else:
            print("  ✗ Ollama command failed")
            return False
    except FileNotFoundError:
        print("  ✗ Ollama is not installed")
        print("    Install from: https://ollama.com")
        return False
    except Exception as e:
        print(f"  ✗ Error checking Ollama: {e}")
        return False


def check_ollama_running():
    """Check if Ollama service is running"""
    print("\nChecking Ollama service...")
    try:
        import urllib.request
        req = urllib.request.Request('http://localhost:11434')
        with urllib.request.urlopen(req, timeout=2) as response:
            if response.status == 200:
                print("  ✓ Ollama service is running")
                return True
    except Exception as e:
        print("  ✗ Ollama service is not running")
        print("    Start it with: ollama serve")
        return False


def check_python_packages():
    """Check if required Python packages are installed"""
    print("\nChecking Python packages...")
    packages = {
        'ollama': 'ollama',
        'chromadb': 'chromadb'
    }

    all_installed = True
    for package, import_name in packages.items():
        try:
            __import__(import_name)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} is not installed")
            all_installed = False

    if not all_installed:
        print("\n    Install with: pip install -r requirements.txt")

    return all_installed


def check_models():
    """Check if required models are available"""
    print("\nChecking Ollama models...")
    try:
        import ollama
        models = ollama.list()
        model_names = [m['name'] for m in models['models']]

        required = {
            'llama3.2': False,
            'nomic-embed-text': False
        }

        for model_name in model_names:
            for required_name in required.keys():
                if required_name in model_name:
                    required[required_name] = True

        for model, found in required.items():
            if found:
                print(f"  ✓ {model}")
            else:
                print(f"  ✗ {model} not found")
                print(f"    Pull with: ollama pull {model}")

        return all(required.values())

    except Exception as e:
        print(f"  ✗ Error checking models: {e}")
        return False


def check_sample_docs():
    """Check if sample documents exist"""
    print("\nChecking sample documents...")
    from pathlib import Path

    docs_dir = Path('sample_docs')
    if not docs_dir.exists():
        print("  ✗ sample_docs directory not found")
        return False

    required_docs = [
        'ollama_intro.txt',
        'rag_explained.md',
        'python_ollama.txt',
        'model_comparison.txt'
    ]

    all_found = True
    for doc in required_docs:
        doc_path = docs_dir / doc
        if doc_path.exists():
            print(f"  ✓ {doc}")
        else:
            print(f"  ✗ {doc} not found")
            all_found = False

    return all_found


def print_summary(results):
    """Print summary of checks"""
    print("\n" + "="*60)
    print("SETUP CHECK SUMMARY")
    print("="*60)

    all_passed = all(results.values())

    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {check}")

    print("="*60)

    if all_passed:
        print("\n🎉 All checks passed! You're ready to run the demos.")
        print("\nStart with:")
        print("  python 01_basic_ollama_demo.py")
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
        print("\nQuick setup:")
        print("  1. Install Ollama: https://ollama.com")
        print("  2. Start Ollama: ollama serve")
        print("  3. Pull models: ollama pull llama3.2 && ollama pull nomic-embed-text")
        print("  4. Install packages: pip install -r requirements.txt")

    return all_passed


def main():
    print("="*60)
    print("OLLAMA DEMO SETUP VERIFICATION")
    print("="*60)
    print("\nThis script will verify your environment is ready.\n")

    results = {
        'Python Version': check_python_version(),
        'Ollama Installed': check_ollama_installed(),
        'Ollama Running': check_ollama_running(),
        'Python Packages': check_python_packages(),
        'Required Models': check_models(),
        'Sample Documents': check_sample_docs()
    }

    all_passed = print_summary(results)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
