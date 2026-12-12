"""Sample album descriptions from a fine-tuned model and show the image prompt each would produce."""
import argparse
import time

import transformers

from albumgen import config
from albumgen.release_format import image_prompt, parse_description
from albumgen.text_model import generate_description, load_model


def main():
    parser = argparse.ArgumentParser(description='Sample album descriptions from a fine-tuned model',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model-path', default=config.DESCRIPTION_MODEL,
                        help='A full model or a LoRA adapter directory')
    parser.add_argument('--prompt', default=config.DESCRIPTION_PROMPT,
                        help='Text after EOS that starts a description; depends on the model, see albumgen/config.py')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--count', type=int, default=10, help='Number of descriptions to sample')
    args = parser.parse_args()

    model, tokenizer = load_model(args.model_path)
    transformers.set_seed(int(time.time()))

    for _ in range(args.count):
        description = generate_description(model, tokenizer, args.prompt, temperature=args.temperature)
        print(description)
        try:
            album = parse_description(description)
        except ValueError as e:
            print(f'(does not parse: {e})\n')
            continue
        print(image_prompt(album['artist'], album['title'], album['genre'], album['year'], album['tracklist']))
        print()


if __name__ == '__main__':
    main()
