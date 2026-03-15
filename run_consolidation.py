import sys
import os
from src.data_prep import consolidate_trashnet

# Define paths
base_dir = r"c:\Users\tejas\VSCodeProjects\CSS486\Final Project\TrashNet\trashnet\data\dataset-resized"
target_dir = r"c:\Users\tejas\VSCodeProjects\CSS486\Final Project\data\consolidated"

if __name__ == "__main__":
    print(f"Starting consolidation from {base_dir} to {target_dir}")
    success = consolidate_trashnet(base_dir, target_dir)
    
    if success:
        print("Consolidation successful.")
        # Verify counts
        for cls in ['Recyclable', 'Landfill']:
            path = os.path.join(target_dir, cls)
            if os.path.exists(path):
                print(f"{cls}: {len(os.listdir(path))} files")
    else:
        print("Consolidation failed.")
        sys.exit(1)
