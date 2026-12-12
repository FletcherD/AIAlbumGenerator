"""Generate reviews for an album, given its cover caption, with a fine-tuned review model."""
import argparse

from albumgen.text_model import generate_reviews, load_model


def print_reviews(model, tokenizer, caption, args):
    reviews = generate_reviews(model, tokenizer, caption, args.max_new_tokens, args.temperature,
                               args.num_samples)
    print('-' * 30)
    for review in reviews:
        print(review)
        print('-' * 30)


def main():
    parser = argparse.ArgumentParser(description='Generate album reviews with a fine-tuned review model',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model-path', required=True, help='A full model or a LoRA adapter directory')
    parser.add_argument('--caption', help='Cover caption: Album cover of "TITLE" by "ARTIST". GENRES, YEAR.')
    parser.add_argument('--interactive', action='store_true', help='Read captions from stdin')
    parser.add_argument('--max-new-tokens', type=int, default=200, help='Maximum length of a generated review')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--num-samples', type=int, default=1, help='Number of reviews per album')
    args = parser.parse_args()
    if not args.interactive and not args.caption:
        parser.error('give --caption or --interactive')

    model, tokenizer = load_model(args.model_path)

    if args.interactive:
        print('Enter a cover caption. "quit" exits.')
        while True:
            caption = input('> ').strip()
            if caption.lower() == 'quit':
                break
            if caption:
                print_reviews(model, tokenizer, caption, args)
    else:
        print_reviews(model, tokenizer, args.caption, args)


if __name__ == '__main__':
    main()
