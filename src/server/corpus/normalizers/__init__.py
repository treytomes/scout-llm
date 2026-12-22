# corpus/normalizers/__init__.py

from .tiny_stories_normalizer import TinyStoriesNormalizer
from .tinystories_dialogue_normalizer import TinyStoriesDialogueNormalizer
from .wild_chat_normalizer import WildChatNormalizer
from .daily_dialog_normalizer import DailyDialogNormalizer
from .soda_normalizer import SodaNormalizer
from .scout_dialogue_normalizer import ScoutDialogueNormalizer

# Module 2 — reflective corpus
from .seneca_letters_normalizer import SenecaLettersNormalizer
from .meditations_normalizer import MeditationsNormalizer
from .anne_frank_diary_normalizer import AnneFrankDiaryNormalizer
from .rilke_letters_normalizer import RilkeLettersNormalizer
from .carver_letters_normalizer import CarverLettersNormalizer
from .douglass_narrative_normalizer import DouglassNarrativeNormalizer
from .washington_slavery_normalizer import WashingtonSlaveryNormalizer
from .mill_autobiography_normalizer import MillAutobiographyNormalizer
from .emerson_essays_normalizer import EmersonFirstSeriesNormalizer, EmersonSecondSeriesNormalizer
from .kempis_imitation_normalizer import KempisImitationNormalizer
from .thoreau_walden_normalizer import ThoreauWaldenNormalizer
from .augustine_confessions_normalizer import AugustineConfessionsNormalizer
from .epictetus_discourses_normalizer import EpictetusDiscoursesNormalizer
from .james_varieties_normalizer import JamesVarietiesNormalizer
from .montaigne_essays_normalizer import MontaigneEssaysNormalizer


__all__ = [
    'TinyStoriesNormalizer',
    'TinyStoriesDialogueNormalizer',
    'WildChatNormalizer',
    'DailyDialogNormalizer',
    'SodaNormalizer',
    'ScoutDialogueNormalizer',
    # Module 2
    'SenecaLettersNormalizer',
    'MeditationsNormalizer',
    'AnneFrankDiaryNormalizer',
    'RilkeLettersNormalizer',
    'CarverLettersNormalizer',
    'DouglassNarrativeNormalizer',
    'WashingtonSlaveryNormalizer',
    'MillAutobiographyNormalizer',
    'EmersonFirstSeriesNormalizer',
    'EmersonSecondSeriesNormalizer',
    'KempisImitationNormalizer',
    'ThoreauWaldenNormalizer',
    'AugustineConfessionsNormalizer',
    'EpictetusDiscoursesNormalizer',
    'JamesVarietiesNormalizer',
    'MontaigneEssaysNormalizer',
]