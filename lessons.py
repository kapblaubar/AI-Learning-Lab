"""Small, reproducible lessons. Only the final lesson uses answer-only training."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TITLES = {'english': '1. English', 'facts': '2. Facts', 'reading': '3. Stories and poems',
          'answers': '4. Questions and answers'}

# Lesson 4 questions are independent of the editable reading material.
EXTRA_QUESTIONS = [
    ('A composer.', 'What was Mozart by profession?', 'What job did Mozart have?', "What was Mozart's occupation?"),
    ('Classical music.', 'What music did Mozart compose?', 'What style did Mozart compose?', 'What kind of music did Mozart write?'),
    ('Salzburg.', 'Where was Mozart born?', 'Name the birthplace of Mozart.', 'In which city was Mozart born?'),
    ('Water.', 'What did Din bring the soldiers?', 'What did Gunga Din deliver?', 'What did the soldiers receive from Din?'),
    ('A water carrier.', 'What was the job of Gunga Din?', 'What was Din by trade?', 'What job did Gunga Din have?'),
    ('A mammal.', 'Which animal group includes the mongoose?', 'How is a mongoose classified?', 'What class of animal is a mongoose?'),
    ('Rome.', 'Name the Italian capital.', 'What city serves as the capital of Italy?', "Which city is Italy's capital?"),
    ('France.', 'Which nation has Paris as its capital?', 'Paris is the capital of what nation?', 'What country has its capital in Paris?'),
    ('Bread.', 'What food does a baker bake?', 'What does a baker make from dough?', 'What food can a baker make?'),
    ('A compass.', 'What tool shows direction?', 'Which tool points north?', 'What instrument helps us find north?'),
    ('Rome.', 'Which city does Ada live in?', 'Name the city where Ada lives.', 'In what city does Ada live?'),
    ('A dog.', 'What animal does Ben own?', "What is Ben's pet?", 'What kind of pet does Ben own?'),
]

STORIES = """The lost key
Mira took a brass key to the garden. She put it under a blue pot while she dug a hole.
When the rain came, she ran inside. Later she remembered the pot and found the key there.

The crossing
A storm had washed away the bridge. Eli wanted to cross the river to visit his aunt.
He waited until the water was calm. A neighbor took him across in a small boat.

The loaf
Ben walked to the bakery with his dog. Outside, he tied the leash to a post.
The baker lifted a warm loaf from the oven. Ben bought the bread and carried it home.

Music in the square
Ada lives in Rome. One evening she heard a violin in the square.
The player was performing a piece by Mozart. Ada sat down to listen until sunset.
"""

def english():
    lines = ['One bird sings. Two birds sing. Yesterday they sang. Tomorrow they will sing.',
             'The box is empty because I took out the books. I put them back, so it is full again.']
    for name, pronoun in [('Mira','She'), ('Eli','He'), ('Ada','She'), ('Ben','He'), ('Nina','She'), ('Sam','He')]:
        for item in ('book','bag','cup','hat','key','map','coat','pen'):
            for color in ('red','green','blue','yellow'):
                noun = f'{color} {item}'
                lines.extend([
                    f'{name} has a {noun}. {pronoun} puts the {item} on the table. Where is the {item}? It is on the table.',
                    f'Yesterday {name} bought a {noun}. Today {pronoun.lower()} is using it. What color is it? It is {color}.',
                    f'Did {name} lose the {item}? No, {pronoun.lower()} left it at home. Tomorrow {pronoun.lower()} will bring it back.',
                    f'There are two {item}s on the shelf. One is {color}. The other is white. Which one belongs to {name}? The {color} one.',
                ])
    return '\n'.join(lines)

FACT_FILE = ROOT / 'knowledge' / 'facts.txt'


def fact_library():
    text = FACT_FILE.read_text()
    return dict(text=text, version=hashlib.sha256(text.encode()).hexdigest())


def save_facts(body):
    if body['version'] != fact_library()['version']:
        raise ValueError('Facts changed in another tab. Copy your edits before reloading.')
    text = body['text'].replace('\r\n', '\n').replace('\r', '\n')
    if not text.strip():
        raise ValueError('Keep at least one fact.')
    for n, line in enumerate(text.split('\n'), 1):
        if not line.isascii() or not line.isprintable():
            raise ValueError(f'Line {n} needs plain ASCII text and straight quotes.')
    tmp = FACT_FILE.with_suffix('.tmp')
    tmp.write_text(text, encoding='ascii')
    tmp.replace(FACT_FILE)
    return fact_library()


def reading(stage):
    text = english()
    if stage != 'english':
        facts = fact_library()['text'].rstrip('\n')
        text = (facts + '\n') * 24 + text
    if stage == 'reading':
        poems = [(ROOT / 'data' / f).read_text('ascii') for f in ('if.txt','gunga_din.txt')]
        text = '\n'.join([STORIES * 12, *(poems * 3), text])
    return text

def questions():
    import knowledge
    groups = knowledge.validate(knowledge.library())
    for answer, first, second, test in EXTRA_QUESTIONS:
        for key, prompts in [('training', (first, second)), ('testing', (test,))]:
            for prompt in prompts:
                if not prompt:
                    continue
                groups[key].append((f'Q: {prompt}\nA: ', answer))
    data = {key: dict(text=''.join(p+a+'\n\n' for p,a in rows)) for key,rows in groups.items()}
    knowledge.validate(data)
    return data['training']['text'], data['testing']['text']
