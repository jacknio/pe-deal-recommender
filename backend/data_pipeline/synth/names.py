"""Curated fictional LP and GP name banks.

Names use rare roots (Zephyr, Nimbus, Ashwood, Caldera, Driftwood, Orion, …)
combined with plausible institutional suffixes. Collision against real
entities is checked at generation time in `build.py` against:
  - backend/data/public/investors.csv::name
  - backend/data/public/funds.csv::gp_firm_name (post-alias)
  - backend/data_pipeline/gp_firm_aliases.py canonical keys
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# LP name tokens
# ---------------------------------------------------------------------------

# Rare/fantasy roots — deliberately uncommon to minimize real-world collision.
_LP_ROOTS = [
    "Zephyr", "Nimbus", "Aster", "Cascade", "Thornwood", "Orion", "Meridian",
    "Blackwater", "Silverpine", "Ironbark", "Kestrel", "Hollyoak", "Larkspur",
    "Rowanvale", "Crestwood", "Alder", "Brynmor", "Clearspring", "Drakemoor",
    "Elderflower", "Ferncliff", "Glencairn", "Havenford", "Inglewood",
    "Juniper", "Kirkby", "Lakewold", "Mossridge", "Northwood", "Oakmere",
    "Pineridge", "Quarrymount", "Rosebank", "Stoneleigh", "Tamarind",
    "Umbrae", "Verdant", "Whitepeak", "Xyleaf", "Yellowstone", "Ashgrove",
    "Briarwood", "Cedarholm", "Dunnfield", "Eastmark", "Fernhill",
    "Greystone", "Highland", "Ironwood", "Jasperdale", "Kingfisher",
    "Larkhill", "Mapleridge", "Nightshade", "Old Harbor", "Palewind",
    "Quill", "Redstone", "Stormlake", "Thistledown", "Underbrook",
    "Vinewood", "Windmere", "Xenithorpe", "Yewbranch", "Zelkova",
    "Amberford", "Braefield", "Coldharbour", "Duneholm", "Evergreen",
    "Foxglove", "Goldbranch", "Hawthorn", "Inkwood", "Jet-Leaf",
    "Kenwood", "Langley", "Moonvale", "Netherfell", "Orchardvale",
    "Pembroke", "Quietmoor", "Ravenhill", "Sootwood", "Thornmire",
    "Undercliff", "Violetstone", "Wintersteel", "Xaverian", "Yarrowfield",
    "Zinnia", "Aldermere", "Birchwood", "Crownhill", "Dapplegrove",
    "Elmhaven", "Fallowmire", "Glimmerbrook", "Hazelvale",
]

_LP_SUFFIXES = {
    "Pension": [
        "Public Employees' Retirement", "State Teachers' Retirement",
        "Municipal Pension Fund", "Public Retirement System",
        "Employees' Pension Trust", "Civic Pension Board",
        "Government Pension Fund", "Retirement Council",
        "Pension Authority", "Retirement Plan",
    ],
    "Sovereign": [
        "Sovereign Investment Authority", "State Investment Corporation",
        "National Wealth Fund", "Strategic Reserve Fund",
        "Public Investment Board", "National Pension Agency",
    ],
    "Endowment": [
        "University Endowment", "Foundation", "Charitable Trust",
        "University Trust", "College Endowment", "Institute Endowment",
        "Endowment Fund", "University Foundation",
    ],
    "Corporate": [
        "Corporation Pension", "Defined Benefit Plan",
        "Retirement Trust", "Pension Trust", "Employee Benefit Plan",
    ],
    "Insurance": [
        "Life & Annuity", "Insurance General Account",
        "Reinsurance Group", "Mutual Insurance", "Life Insurance Fund",
    ],
    "AssetManager": [
        "Capital Partners Fund-of-Funds", "Global Multi-Manager",
        "Alternative Investment Partners", "Private Markets Group",
        "Strategic Alternatives Fund", "Institutional Multi-Strategy",
    ],
    "FamilyOffice": [
        "Family Office", "Private Capital", "Heritage Holdings",
        "Family Wealth Trust", "Single-Family Office", "Capital Holdings",
    ],
}


def lp_name_for(archetype_class: str, root: str) -> str:
    """Compose one LP name for a given archetype_class and root token."""
    import hashlib
    # Stable suffix pick: hash the root to pick a suffix for reproducibility.
    suffixes = _LP_SUFFIXES[archetype_class]
    idx = int(hashlib.sha256(root.encode()).hexdigest(), 16) % len(suffixes)
    return f"{root} {suffixes[idx]}"


def lp_root_pool(n: int, seed: int) -> list[str]:
    """Deterministic draw of `n` LP roots (unique) from the pool."""
    import random
    rng = random.Random(seed)
    if n > len(_LP_ROOTS):
        raise ValueError(
            f"requested {n} LP roots but pool has only {len(_LP_ROOTS)}"
        )
    pool = list(_LP_ROOTS)
    rng.shuffle(pool)
    return pool[:n]


# ---------------------------------------------------------------------------
# GP firm name bank
# ---------------------------------------------------------------------------

_GP_ROOTS = [
    "Ashwood", "Caldera", "Driftwood", "Emberfall", "Flintrock", "Granitepeak",
    "Harrowdene", "Inverness", "Jacobswell", "Kinross", "Laurelbrook",
    "Millford", "Northcliff", "Oakenshield", "Pinebluff", "Quillspire",
    "Redmarch", "Stormwell", "Tamworth", "Underhill", "Vanbrugh", "Westfall",
    "Yarrowstone", "Zenithmoor", "Abbeyford", "Birchmount", "Cobblemere",
    "Dunstable", "Elmwood", "Farleigh", "Goldcastle", "Harrington", "Ivybridge",
    "Jamesford", "Kettleburn", "Langdale", "Marbury", "Newmere", "Othermore",
    "Parkside", "Quenby", "Ravenhurst", "Stonebridge", "Tidewater", "Upton",
    "Vantage", "Whitstone", "Xanthus", "Yorkwell", "Zanthorne",
    "Alder Crest", "Bracken Hollow", "Chesterfield", "Darnley", "Exmoor",
    "Fenwick", "Glenmorgan", "Heathrow", "Inkford", "Jedburgh", "Kenilworth",
    "Lynmouth", "Morgate", "Nethercross", "Oakshott", "Pemberley",
    "Quatermass", "Rockingham", "Stratford", "Tilbury", "Uppermill", "Vernon",
    "Wrenthorpe", "Xavier", "Yateley", "Zelon",
    "Alnwick", "Bucklow", "Corfield", "Dernbrook", "Elford", "Flexham",
    "Grimsby", "Horncastle", "Idbury", "Joskin", "Kinvara", "Llanbury",
    "Milburn", "Needwood", "Oldbury", "Pendrith", "Quinbury", "Roxwell",
    "Sedgemere", "Twyford", "Uxbury", "Valehurst", "Westmoor", "Yarley",
    "Zymdale", "Appleford", "Brockenhurst", "Carfax", "Deerhurst", "Eppleton",
    "Frampton", "Gadbury", "Hadleigh", "Ilchester", "Joddrell", "Kelsmore",
    "Lanivet", "Marston", "Nunthorpe", "Oxenham", "Pilbarrow", "Quentin",
    "Rothbury", "Scarbury", "Teignmouth", "Upperfold", "Vanderloo",
    "Wellsbury", "Yardley", "Zennor",
    "Argent Peak", "Blackbriar", "Cinderhold", "Dawnfield", "Eastholm",
    "Forgewood", "Grimshade", "Highcroft", "Ironcastle", "Jessamine",
    "Kerrigan", "Loxleigh", "Magpiefall", "Nettlehill", "Orchardcross",
    "Pennyroyal", "Quailsford", "Ravenmoor", "Stillwater", "Thornreach",
    "Umberloch", "Verdigris", "Whitetail", "Xerial", "Yewmere", "Zephyrwick",
]

_GP_SUFFIXES = [
    "Capital", "Partners", "Capital Partners", "Equity Partners",
    "Private Equity", "Investments", "Private Capital",
    "Global Partners", "Capital Group", "Holdings",
    "Equity", "Capital Management", "Investment Partners",
]


def gp_name_for(root: str, suffix_idx: int) -> str:
    """Compose a GP firm name deterministically."""
    return f"{root} {_GP_SUFFIXES[suffix_idx % len(_GP_SUFFIXES)]}"


def gp_root_pool(n: int, seed: int) -> list[tuple[str, int]]:
    """Deterministic draw of `n` unique (root, suffix_idx) pairs."""
    import random
    rng = random.Random(seed ^ 0xA5A5)
    pool = [
        (root, i)
        for root in _GP_ROOTS
        for i in range(len(_GP_SUFFIXES))
    ]
    if n > len(pool):
        raise ValueError(f"requested {n} GP names but pool has only {len(pool)}")
    rng.shuffle(pool)
    return pool[:n]


# ---------------------------------------------------------------------------
# Fund series names (within a GP's lineage)
# ---------------------------------------------------------------------------

_SERIES_TOKENS = [
    "", "Capital", "Opportunities", "Growth", "Equity", "Partners",
    "Fund", "Global", "Credit", "Infrastructure", "Secondaries", "Realty",
]

_ROMAN_NUMERALS = [
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
    "XI", "XII", "XIII", "XIV", "XV",
]


def fund_name(gp_name: str, series_token: str, sequence: int) -> str:
    """GP-series pattern: `{GP} {Series} {Roman}` or `{GP} Fund {Roman}`."""
    roman = _ROMAN_NUMERALS[min(sequence - 1, len(_ROMAN_NUMERALS) - 1)]
    if not series_token:
        return f"{gp_name} Fund {roman}"
    return f"{gp_name} {series_token} {roman}"


def series_token_for(strategy: str, seed: int) -> str:
    """Pick a series token consistent with the strategy."""
    # Strategies map to plausible series names
    mapping = {
        "Buyout": ["", "Capital", "Partners", "Equity", "Fund"],
        "Growth": ["Growth", "Capital", "Opportunities"],
        "Venture": ["Ventures", "Early Stage", "Fund"],
        "Credit": ["Credit", "Direct Lending", "Private Credit"],
        "Secondaries": ["Secondaries", "Secondary"],
        "Real Estate": ["Realty", "Real Estate", "Property"],
        "Infrastructure": ["Infrastructure", "Infra"],
    }
    options = mapping.get(strategy, [""])
    import hashlib
    idx = int(hashlib.sha256(f"{strategy}-{seed}".encode()).hexdigest(), 16) % len(options)
    return options[idx]


# ---------------------------------------------------------------------------
# Collision checks
# ---------------------------------------------------------------------------

def assert_no_collision(names: list[str], banned: set[str], label: str) -> None:
    hits = [n for n in names if n in banned]
    if hits:
        raise ValueError(
            f"{label}: {len(hits)} name collision(s) with banned set "
            f"(first 5: {hits[:5]})"
        )
