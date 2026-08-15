from chunkers.fixed_size import main as run_fixed
from chunkers.fixed_size_overlap import main as run_fixed_overlap
from chunkers.semantic import main as run_semantic

if __name__ == "__main__":
    print("=== Running fixed-size chunking ===")
    run_fixed()

    print("\n=== Running fixed-size + overlap chunking ===")
    run_fixed_overlap()

    print("\n=== Running semantic chunking ===")
    run_semantic()

    print("\nAll strategies done.")