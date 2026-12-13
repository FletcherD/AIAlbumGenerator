"""The text formats shared by dataset building, training and generation.

Album description:
    Artist: Gary Numan
    Title: Telekon
    Genre: Electronic, Synth-pop, New Wave
    Year: 1980
    \tA1: This Wreckage
    \tA2: The Aircrash Bureau
"""
import re

EOS_TOKEN = '<|endoftext|>'
DESCRIPTION_PREFIX = '### '

IMAGE_PROMPT = "{genre} album by {artist} titled '{title}' from {year}, tracks include {first_tracks}"

# Z-Image renders text, so its caption quotes the two things printed on a cover and leaves out
# the track names, which are not. IMAGE_PROMPT above is the format the SD 1.5 LoRA was trained on.
COVER_CAPTION = 'Album cover of "{title}" by "{artist}". {genre}, {year}.'
COVER_CAPTION_MAX_CHARS = 300
# A review model continues this with a space and the review
REVIEW_PROMPT = '{caption}\nReview:'

GENRE_SUBSTITUTIONS = {'Folk, World, & Country': 'Folk / World / Country'}


def artist_str(release):
    """Join a Discogs release's artist list into one string, or None if it has no artists."""
    if 'artists' not in release:
        return None
    r = ''
    for artist in release['artists']:
        # Discogs disambiguates same-named artists with a numeric suffix: "Nirvana (2)"
        r += re.sub(r' \([0-9]*\)', '', artist['name'])
        if artist['join'] != '':
            if artist['join'] != ',':
                r += ' '
            r += artist['join'] + ' '
    return r


def genre_str(release, none_without_styles=True):
    """Genres then styles, comma separated.

    The description datasets, their models and the SD 1.5 LoRA were built with a quirk: a release
    without styles gets "None" even if it has genres. none_without_styles=False drops the quirk,
    which the Z-Image cover captions do.
    """
    genres = release.get('genres', []) + release.get('styles', [])
    if not genres or (none_without_styles and 'styles' not in release):
        genres = ['None']
    return ', '.join(GENRE_SUBSTITUTIONS.get(g, g) for g in genres)


def description_str(release, none_without_styles=True):
    r = 'Artist: {}\n'.format(artist_str(release))
    r += 'Title: {}\n'.format(release['title'])
    r += 'Genre: {}\n'.format(genre_str(release, none_without_styles))
    r += 'Year: {}\n'.format(release['year'])
    for track in release['tracklist']:
        r += '\t{position}: {title}\n'.format(**track)
    return r


def image_prompt(artist, title, genre, year, track_titles):
    return IMAGE_PROMPT.format(genre=genre, artist=artist, title=title, year=year,
                               first_tracks=', '.join(track_titles[:3]))


def release_image_prompt(release):
    return image_prompt(artist_str(release), release['title'], genre_str(release), release['year'],
                        [track['title'] for track in release['tracklist']])


def cover_caption(artist, title, genre, year):
    """Caption for the Z-Image cover model. genre is the comma separated genres-then-styles string.

    Training memory grows with caption length, so trailing styles are dropped until the caption fits.
    """
    terms = genre.split(', ')
    while True:
        caption = COVER_CAPTION.format(artist=artist.strip(), title=title.strip(), genre=', '.join(terms), year=year)
        if len(caption) <= COVER_CAPTION_MAX_CHARS or len(terms) == 1:
            return caption
        terms.pop()


def review_prompt(caption):
    return REVIEW_PROMPT.format(caption=caption.strip())


def release_cover_caption(release):
    return cover_caption(artist_str(release), release['title'], genre_str(release, none_without_styles=False),
                         release['year'])


def parse_description(text):
    """Parse a generated album description into a dict.

    Returns artist, title, genre, year, tracklist (titles) and track_lines (the
    "position: title" lines). Raises ValueError if the text does not follow the format.
    """
    text = text.replace(EOS_TOKEN, '').strip().lstrip('#').strip()
    lines = text.split('\n')
    if len(lines) < 5:
        raise ValueError('description has fewer than 5 lines')

    album = {}
    for line, name in zip(lines, ('Artist', 'Title', 'Genre', 'Year')):
        field_name, sep, value = line.partition(': ')
        if not sep or field_name != name:
            raise ValueError(f'expected "{name}: ...", got {line!r}')
        album[name.lower()] = value.strip()

    album['tracklist'] = []
    album['track_lines'] = []
    for line in lines[4:]:
        _, sep, track_title = line.partition(': ')
        if sep and track_title.strip():
            album['tracklist'].append(track_title.strip())
            album['track_lines'].append(line.strip())
    if not album['tracklist']:
        raise ValueError('description has no tracks')
    return album


def album_keys(release):
    """Keys shared by the pressings of one album: its artist and title, and its Discogs master if it has one.

    Two releases with any key in common are treated as the same album.
    """
    keys = []
    artist, title = normalize_for_matching(artist_str(release)), normalize_for_matching(release.get('title'))
    if artist and title:
        keys.append((artist, title))
    if release.get('master_id'):
        keys.append(release['master_id'])
    return keys


def normalize_for_matching(text):
    """Reduce an artist or title to a key for matching albums across datasets."""
    if not text:
        return ''
    text = re.sub(r'\s+', '', text.lower())
    return re.sub(r'[.,!?;:"\'()]', '', text)
