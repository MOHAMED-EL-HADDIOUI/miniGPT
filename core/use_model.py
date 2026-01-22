import torch
import os
from model import MiniGPT
from tokenizer import FastBPETokenizer
import platform


def clear_screen():
    if platform.system() == "Windows":
        os.system("cls")
    else:
        os.system("clear")


def list_models(path):
    files = [f for f in os.listdir(path) if f.endswith(".pt")]
    if not files:
        print("[ERROR] No model files found in this folder!")
        return []
    files.sort(key=lambda f: os.path.getmtime(os.path.join(path, f)), reverse=True)
    for i, f in enumerate(files):
        print(f"{i + 1}. {f}")
    return files


device = "cuda" if torch.cuda.is_available() else "cpu"

models_root = "models_g2"

while True:
    clear_screen()
    folders = [
        f
        for f in os.listdir(models_root)
        if os.path.isdir(os.path.join(models_root, f))
    ]
    files = [f for f in os.listdir(models_root) if f.endswith(".pt")]

    if not folders and not files:
        print("[ERROR] No model folders or files found!")
        input("Press Enter to exit...")
        exit()

    print("[*] Available:")
    all_items = []
    for i, f in enumerate(folders):
        print(f"{i + 1}. [FOLDER] {f}")
        all_items.append(("folder", f))
    for i, f in enumerate(files):
        file_size = os.path.getsize(os.path.join(models_root, f)) / (1024 * 1024)
        print(f"{len(folders) + i + 1}. [FILE] {f} ({file_size:.2f} MB)")
        all_items.append(("file", f))

    choice = input("\nEnter number to select (or 'quit' to exit): ").strip()
    if choice.lower() == "quit":
        exit()
    if not choice.isdigit() or not (1 <= int(choice) <= len(all_items)):
        continue

    item_type, item_name = all_items[int(choice) - 1]

    if item_type == "folder":
        folder_selected = item_name
        folder_path = os.path.join(models_root, folder_selected)
        print(f"[*] Models in folder '{folder_selected}':")
        files = list_models(folder_path)
        if not files:
            input("Press Enter to go back...")
            continue
        choice2 = input("Enter model number to load (or 'back' to go back): ").strip()
        if choice2.lower() == "back":
            continue
        if not choice2.isdigit() or not (1 <= int(choice2) <= len(files)):
            continue
        model_file = files[int(choice2) - 1]
    else:
        folder_path = models_root
        model_file = item_name

    clear_screen()
    print(f"Loading model '{model_file}'...")
    model_path = os.path.join(folder_path, model_file)
    checkpoint = torch.load(model_path, map_location=device)

    tokenizer_path = os.path.join(folder_path, "tokenizer.json")
    if os.path.exists(tokenizer_path):
        tokenizer = FastBPETokenizer()
        tokenizer.load(tokenizer_path)
        print("[OK] Tokenizer loaded from json file.")
    else:
        print("[WARNING] tokenizer.json not found. Using vocab from checkpoint.")
        tokenizer = FastBPETokenizer(vocab_size=5000)

    config = checkpoint["config"]
    embed_dim = config["embed_dim"]
    num_heads = config["num_heads"]
    num_layers = config["num_layers"]
    max_seq_len = config["max_seq_len"]

    vocab = checkpoint["vocab"]
    tokenizer.tokenizer.token_to_id = vocab
    tokenizer.token_to_id = vocab
    tokenizer.id_to_token = {v: k for k, v in vocab.items()}
    tokenizer.tokenizer.id_to_token = tokenizer.id_to_token
    vocab_size = len(vocab)

    model = MiniGPT(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"[OK] Model '{model_file}' is ready!")

    def generate_text(model, tokenizer, prompt="", max_len=5000, temperature=1.0):
        model.eval()
        input_ids = tokenizer.encode(prompt)
        if len(input_ids) == 0:
            input_ids = [0]
        generated = torch.tensor([input_ids], dtype=torch.long).to(device)

        with torch.no_grad():
            for _ in range(max_len):
                logits = model(generated)
                if logits.size(1) == 0:
                    break
                next_token_logits = logits[0, -1, :]
                probs = torch.softmax(next_token_logits / temperature, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)
                generated = torch.cat([generated, next_token_id.unsqueeze(0)], dim=1)

        text_out = tokenizer.decode(generated[0].tolist())
        return text_out

    while True:
        clear_screen()
        print("Select mode:")
        print("1. Auto-generate text (press Enter to generate)")
        print("2. Chat with model (enter prompts)")
        print("Type 'back' to select another model or 'quit' to exit.")
        mode_choice = input("Choice: ").strip().lower()

        if mode_choice == "/quit":
            exit()
        elif mode_choice == "/back":
            break
        elif mode_choice == "1" or mode_choice == "":
            print("Press Enter to generate text, 'quit' to exit, 'back' to go back")
            while True:
                user_input = input()
                if user_input.lower() == "/quit":
                    exit()
                if user_input.lower() == "/back":
                    break
                text = generate_text(model, tokenizer, prompt="", max_len=50)
                print("\n[TEXT] Generated text:")
                print(text)
                print("\n---\nPress Enter again or type 'back'/'quit'")
        elif mode_choice == "2":
            print("Enter 'quit' to exit, 'back' to go back")
            while True:
                user_prompt = input("You: ")
                if user_prompt.lower() == "/quit":
                    exit()
                if user_prompt.lower() == "/back":
                    break
                text = generate_text(model, tokenizer, prompt=user_prompt, max_len=50)
                print(f"Model: {text}")
