"""Generate reviews for an album description with a fine-tuned review model."""
import argparse

from albumgen.text_model import generate_reviews, load_model


def print_reviews(model, tokenizer, description, args):
    reviews = generate_reviews(model, tokenizer, description, args.max_new_tokens, args.temperature,
                               args.num_samples)
    print('-' * 30)
    for review in reviews:
        print(review)
        print('-' * 30)


def main():
    parser = argparse.ArgumentParser(description='Generate album reviews with a fine-tuned review model',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model-path', required=True, help='A full model or a LoRA adapter directory')
    parser.add_argument('--album-description',
                        help=r'Album description: "Artist: ...\nTitle: ...\nGenre: ...\nYear: ..."')
    parser.add_argument('--interactive', action='store_true', help='Read album descriptions from stdin')
    parser.add_argument('--max-new-tokens', type=int, default=500, help='Maximum length of a generated review')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--num-samples', type=int, default=1, help='Number of reviews per album')
    args = parser.parse_args()
    if not args.interactive and not args.album_description:
        parser.error('give --album-description or --interactive')

    model, tokenizer = load_model(args.model_path)

    if args.interactive:
        print('Enter an album description on one line, with \\n between fields. "quit" exits.')
        while True:
            description = input('> ').strip()
            if description.lower() == 'quit':
                break
            if description:
                print_reviews(model, tokenizer, description.replace('\\n', '\n'), args)
    else:
        print_reviews(model, tokenizer, args.album_description.replace('\\n', '\n'), args)


if __name__ == '__main__':
    main()
