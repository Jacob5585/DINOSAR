import os
import subprocess
import sys
import argparse

parser = argparse.ArgumentParser()

SCRIPT_NAME = "test_object_detection.py"
BATCH_SIZE = "50"
# SCORE_THRESHOLD = "0.50"
parser.add_argument("--score_threshold", type=str, default=0.50)
args = parser.parse_args()
SCORE_THRESHOLD = args.score_threshold



RUN_CONFIGURATIONS = [
    {
        "model_type": "vit",
        "backbone": r"weights\checkpoint_reg_vit_lora.pth",
        "detection_head": r"weights\vit_small_lora_fasterrcnn_head_sardet100k.pth",
        "lora_level": "subtle"
    },
    {
        "model_type": "vit",
        "backbone": r"weights\checkpoint_reg_vit_lora_heavy.pth",
        "detection_head": r"weights\vit_small_lora_heavy_fasterrcnn_head_sardet100k.pth",
        "lora_level": "heavy"
    },
    {
        "model_type": "vit",
        "backbone": r"weights\checkpoint_reg_vit_scratch.pth",
        "detection_head": r"weights\vit_small_scratch_fasterrcnn_head_sardet100k.pth",
        "lora_level": "None"
    },
    {
        "model_type": "swin",
        "backbone": r"weights\checkpoint_swin_lora.pth",
        "detection_head": r"weights\swin_tiny_lora_fasterrcnn_head_sardet100k.pth",
        "lora_level": "subtle"
    },
    {
        "model_type": "swin",
        "backbone": r"weights\checkpoint_swin_lora_heavy.pth",
        "detection_head": r"weights\swin_tiny_lora_heavy_fasterrcnn_head_sardet100k.pth",
        "lora_level": "heavy"
    },
    {
        "model_type": "swin",
        "backbone": r"weights\checkpoint_swin_scratch.pth",
        "detection_head": r"weights\swin_tiny_scratch_fasterrcnn_head_sardet100k.pth",
        "lora_level": "None"
    }
]

def run_tests():
    # Quick sanity check to ensure the target script exists
    if not os.path.exists(SCRIPT_NAME):
        print(f"Error: {SCRIPT_NAME} not found in the current directory.")
        sys.exit(1)

    for i, config in enumerate(RUN_CONFIGURATIONS, start=1):
        print("=" * 60)
        print(f"STARTING RUN {i}/{len(RUN_CONFIGURATIONS)}")
        print(f"Model Type: {config['model_type']}")
        print(f"Backbone:   {config['backbone']}")
        print(f"Head:       {config['detection_head']}")
        print(f"LORA:       {config['lora_level']}")
        print("=" * 60)

        # Construct the command as a list to handle file paths safely
        command = [
            sys.executable, SCRIPT_NAME,
            "--model_type", config["model_type"],
            "--backbone_checkpoint", config["backbone"],
            "--detection_head_checkpoint", config["detection_head"],
            "--batch_size", BATCH_SIZE,
            "--score_threshold", SCORE_THRESHOLD,
            "--lora_level", config["lora_level"]
        ]

        try:
            # Executes the command and streams the output directly to the console
            result = subprocess.run(command, check=True, text=True)
            print(f"\n[SUCCESS] Run {i} completed successfully.\n")
            
        except subprocess.CalledProcessError as e:
            print(f"\n[ERROR] Run {i} failed with exit code {e.returncode}.\n")
            # Optional: uncomment the line below if you want the entire loop to stop upon a single failure
            # sys.exit(e.returncode)

    print("All configured runs have completed.")

if __name__ == "__main__":
    run_tests()