import re
import math

# Daftar kata satuan dan kata keterangan yang umum di resep Indonesia
UNITS = [
    "kilogram", "kg", "gram", "gr", "g", "ons", "liter", "ltr", "ml", "cc",
    "sdm", "sdt", "sendok makan", "sendok teh", "siung", "buah", "biji",
    "butir", "ekor", "potong", "ptg", "papan", "kotak", "balok", "ikat",
    "iket", "genggam", "bungkus", "bks", "sachet", "sch", "bngks", "kaleng",
    "botol", "gelas", "cangkir", "cup", "mangkok", "mangkuk", "lembar", "lbr",
    "batang", "btg", "tangkai", "ruas", "cm", "jari", "jempol", "keping",
    "kuntum", "bonggol", "siung", "pucuk", "sejumput", "jumput", "secukupnya",
    "seikhlasnya", "sesuai selera", "sedikit", "setengah", "seperempat",
    "pack", "pak", "plastik", "piring", "siung", "siung", "kecil", "sedang", "besar",
]

HEADER_PATTERNS = [
    r"^bumbu\b", r"^bahan\b", r"^pelengkap\b", r"^topping\b", r"^taburan\b",
    r"^saus\s*:?$", r"^saos\s*:?$", r"^kuah\s*:?$", r"^sambal\s*:?$",
    r"^marinasi\b", r"^baluran\b", r"^pencelup\b", r"^celupan\b",
    r"^olesan\b", r"^isian\b", r"^kulit\s*:?$", r"^adonan\b", r"^untuk\b",
    r"^note\b", r"^catatan\b", r"^opsional\s*:?$", r"^tambahan\s*:?$",
]

# Kata kerja / kondisi pengolahan yang dibuang saat mengekstrak nama bahan inti
PREP_WORDS = [
    "iris", "diiris", "potong", "dipotong", "cincang", "dicincang", "halus",
    "dihaluskan", "geprek", "digeprek", "memarkan", "dimemarkan", "rajang",
    "dirajang", "parut", "diparut", "kupas", "dikupas", "cuci", "dicuci",
    "bersih", "rebus", "direbus", "goreng", "digoreng", "bakar", "dibakar",
    "panggang", "dipanggang", "kukus", "dikukus", "sangrai", "disangrai",
    "suwir", "disuwir", "serut", "diserut", "belah", "dibelah", "buang",
    "dibuang", "bijinya", "kulitnya", "tulangnya", "tipis", "tebal", "kotak",
    "dadu", "memanjang", "serong", "bulat", "kasar", "segar", "matang",
    "mentah", "siap pakai", "instan", "instant", "merk", "merek", "optional",
    "opsional", "skip", "boleh", "jika suka", "kalau suka", "kalo suka",
    "sesuai selera", "secukupnya", "kira kira", "kurang lebih", "pakai",
    "pake", "me", "saya", "aku", "bisa", "diganti", "bila suka", "utk", "untuk",
    "yg", "yang", "dan", "atau", "dengan", "tanpa", "saja", "aja", "lagi",
    "sudah", "udah", "telah", "direndam", "rendam", "air panas", "suhu ruang",
    "dingin", "hangat", "panas", "kocok", "dikocok", "lepas", "ulek", "diulek",
    "blender", "diblender", "tumbuk", "ditumbuk", "sobek", "disobek", "petik",
    "dipetik", "siangi", "disiangi", "hilangkan", "dilarutkan", "larutkan",
]

# Normalisasi sinonim & typo bahan masakan Indonesia (urutan penting: frasa panjang dulu)
SYNONYM_MAP = [
    ("bawang merah", ["bawang merah", "bamer", "bwg merah", "bw merah", "b.merah", "brambang"]),
    ("bawang putih", ["bawang putih", "baput", "bwg putih", "bw putih", "b.putih"]),
    ("bawang bombay", ["bawang bombay", "bawang bombai", "bombay", "bombai"]),
    ("daun bawang", ["daun bawang", "loncang", "bawang daun", "bawang prei", "daun prei"]),
    ("cabai rawit", ["cabai rawit", "cabe rawit", "cengek", "rawit merah", "rawit hijau", "rawit ijo", "rawit setan", "rawit"]),
    ("cabai merah", ["cabai merah", "cabe merah", "cabai keriting", "cabe keriting", "cabe kriting", "cabai kriting", "cabe besar", "cabai besar", "lombok merah"]),
    ("cabai hijau", ["cabai hijau", "cabe hijau", "cabe ijo", "cabai ijo", "lombok ijo"]),
    ("cabai", ["cabai", "cabe", "lombok"]),
    ("saus tiram", ["saus tiram", "saos tiram", "saori saus tiram", "saori tiram", "saori"]),
    ("saus sambal", ["saus sambal", "saos sambal", "saus cabe", "saos cabe", "saus cabai"]),
    ("saus tomat", ["saus tomat", "saos tomat"]),
    ("saus teriyaki", ["saus teriyaki", "saos teriyaki", "teriyaki"]),
    ("kecap asin", ["kecap asin"]),
    ("kecap inggris", ["kecap inggris"]),
    ("kecap manis", ["kecap manis", "kecap bango", "kecap abc", "kecap sedap", "kecap"]),
    ("minyak wijen", ["minyak wijen"]),
    ("minyak goreng", ["minyak goreng", "minyak sayur", "minyak kelapa", "minyak untuk menggoreng", "minyak untuk menumis", "minyak"]),
    ("kaldu bubuk", ["kaldu bubuk", "kaldu ayam", "kaldu sapi", "kaldu jamur", "royco", "masako", "totole", "penyedap rasa", "penyedap", "micin", "vetsin", "sasa", "ajinomoto"]),
    ("gula merah", ["gula merah", "gula jawa", "gula aren", "gula palem"]),
    ("gula", ["gula pasir", "gula putih", "gula"]),
    ("garam", ["garam halus", "garam dapur", "garam"]),
    ("merica", ["merica bubuk", "lada bubuk", "lada putih", "lada hitam", "ladaku", "merica", "lada"]),
    ("ketumbar", ["ketumbar bubuk", "ketumbar"]),
    ("kunyit", ["kunyit bubuk", "kunyit", "kunir"]),
    ("lengkuas", ["lengkuas", "laos"]),
    ("jahe", ["jahe"]),
    ("kencur", ["kencur"]),
    ("kemiri", ["kemiri"]),
    ("serai", ["serai", "sereh"]),
    ("daun salam", ["daun salam"]),
    ("daun jeruk", ["daun jeruk purut", "daun jeruk"]),
    ("daun kunyit", ["daun kunyit"]),
    ("daun pandan", ["daun pandan"]),
    ("daun kemangi", ["daun kemangi", "kemangi"]),
    ("seledri", ["daun seledri", "seledri"]),
    ("jeruk nipis", ["jeruk nipis", "air jeruk nipis"]),
    ("jeruk limau", ["jeruk limau", "jeruk limo"]),
    ("asam jawa", ["asam jawa", "asem jawa", "air asam"]),
    ("terasi", ["terasi", "belacan"]),
    ("tauco", ["tauco", "taoco"]),
    ("petis", ["petis"]),
    ("santan", ["santan kara", "santan instan", "santan kental", "santan cair", "santan kelapa", "santan"]),
    ("margarin", ["margarin", "mentega", "blueband", "blue band", "butter"]),
    ("tepung terigu", ["tepung terigu", "terigu"]),
    ("tepung maizena", ["tepung maizena", "maizena"]),
    ("tepung tapioka", ["tepung tapioka", "tepung kanji", "tepung sagu", "tapioka", "kanji", "aci"]),
    ("tepung beras", ["tepung beras"]),
    ("tepung bumbu", ["tepung bumbu", "tepung serbaguna", "sajiku", "kobe", "tepung crispy"]),
    ("tepung roti", ["tepung roti", "tepung panir", "panir"]),
    ("telur puyuh", ["telur puyuh", "telor puyuh"]),
    ("telur asin", ["telur asin", "telor asin"]),
    ("telur", ["telur ayam", "telor ayam", "telur bebek", "telur negeri", "telur kampung", "telur", "telor"]),
    ("ceker ayam", ["ceker ayam", "ceker"]),
    ("ati ampela", ["ati ampela", "hati ampela", "ampela"]),
    ("fillet ayam", ["fillet ayam", "dada ayam fillet", "ayam fillet"]),
    ("sayap ayam", ["sayap ayam", "wings"]),
    ("ayam", ["daging ayam", "ayam kampung", "ayam broiler", "ayam negeri", "ayam potong", "dada ayam", "paha ayam", "ayam"]),
    ("tahu", ["tahu putih", "tahu kuning", "tahu sutera", "tahu sutra", "tahu pong", "tahu sumedang", "tahu cina", "tahu kulit", "tahu bandung", "tahu"]),
    ("tempe", ["tempe mendoan", "tempe papan", "tempe semangit", "tempe"]),
    ("tauge", ["tauge", "toge", "taoge", "kecambah"]),
    ("kangkung", ["kangkung"]),
    ("bayam", ["bayam"]),
    ("brokoli", ["brokoli"]),
    ("kembang kol", ["kembang kol", "bunga kol"]),
    ("kol", ["kubis", "kol"]),
    ("sawi hijau", ["sawi hijau", "caisim", "cesim", "sawi manis"]),
    ("sawi putih", ["sawi putih"]),
    ("pakcoy", ["pakcoy", "pokcoy", "bokchoy", "bakcoy"]),
    ("sawi", ["sawi"]),
    ("wortel", ["wortel"]),
    ("buncis", ["buncis"]),
    ("kacang panjang", ["kacang panjang"]),
    ("terong", ["terong ungu", "terong hijau", "terong lalap", "terong"]),
    ("labu siam", ["labu siam", "manisa", "jipang"]),
    ("oyong", ["oyong", "gambas"]),
    ("pare", ["pare", "paria"]),
    ("daun singkong", ["daun singkong"]),
    ("daun pepaya", ["daun pepaya"]),
    ("jagung manis", ["jagung manis", "jagung pipil", "jagung"]),
    ("jagung muda", ["jagung muda", "putren", "baby corn"]),
    ("kentang", ["kentang"]),
    ("tomat", ["tomat merah", "tomat hijau", "tomat cherry", "tomat"]),
    ("timun", ["mentimun", "ketimun", "timun"]),
    ("jamur tiram", ["jamur tiram"]),
    ("jamur kancing", ["jamur kancing", "jamur champignon"]),
    ("jamur kuping", ["jamur kuping"]),
    ("jamur enoki", ["jamur enoki", "enoki"]),
    ("jamur", ["jamur"]),
    ("petai", ["petai", "pete"]),
    ("jengkol", ["jengkol"]),
    ("nangka muda", ["nangka muda", "tewel", "gori"]),
    ("melinjo", ["daun melinjo", "melinjo", "mlinjo"]),
    ("kacang tanah", ["kacang tanah"]),
    ("kacang merah", ["kacang merah"]),
    ("bakso", ["bakso sapi", "bakso ayam", "bakso", "baso"]),
    ("sosis", ["sosis ayam", "sosis sapi", "sosis"]),
    ("kornet", ["kornet"]),
    ("keju", ["keju cheddar", "keju parut", "keju mozarella", "keju"]),
    ("susu", ["susu cair", "susu uht", "susu full cream", "susu kental manis", "susu"]),
    ("bihun", ["bihun"]),
    ("soun", ["soun", "sohun"]),
    ("mie", ["mie instan", "indomie", "mie telur", "mie kuning", "mie basah", "mie", "mi"]),
    ("kulit lumpia", ["kulit lumpia", "kulit pangsit"]),
    ("kerupuk", ["kerupuk", "krupuk"]),
    ("kayu manis", ["kayu manis"]),
    ("cengkeh", ["cengkeh", "cengkih"]),
    ("pala", ["pala bubuk", "buah pala", "pala"]),
    ("jinten", ["jinten", "jintan"]),
    ("kapulaga", ["kapulaga"]),
    ("bunga lawang", ["bunga lawang", "pekak"]),
    ("madu", ["madu"]),
    ("mayones", ["mayones", "mayonaise", "mayo"]),
    ("cuka", ["cuka makan", "cuka"]),
    ("air", ["air matang", "air bersih", "air es", "air"]),
]

# Keyword sayuran untuk deteksi kategori "sayur"
VEG_KEYWORDS = {
    "kangkung", "bayam", "brokoli", "kembang kol", "kol", "sawi hijau",
    "sawi putih", "pakcoy", "sawi", "wortel", "buncis", "kacang panjang",
    "terong", "tauge", "labu siam", "oyong", "pare", "daun singkong",
    "daun pepaya", "jagung muda", "jamur tiram", "jamur kancing",
    "jamur kuping", "jamur enoki", "jamur", "nangka muda", "melinjo",
}

VEG_TITLE_KEYWORDS = [
    "sayur", "kangkung", "bayam", "brokoli", "sawi", "pakcoy", "pokcoy",
    "caisim", "buncis", "kacang panjang", "terong", "tauge", "toge", "wortel",
    "kol", "kubis", "labu siam", "oyong", "pare", "genjer", "daun singkong",
    "daun pepaya", "capcay", "cap cay", "lodeh", "asem", "urap", "pecel",
    "gado", "kembang kol", "bunga kol", "putren", "jamur", "rebung",
    "nangka muda", "kelor", "melinjo", "sop sayur", "sup sayur", "bening",
]

# Estimasi harga pasar Indonesia (Rupiah) per bahan:
# format: nama_bahan -> (harga_per_kg_atau_liter, harga_per_satuan_umum, harga_default_per_resep)
PRICE_TABLE = {
    # Protein utama
    "ayam": (38000, 35000, 18000),         # ~38rb/kg, 35rb/ekor, default 1/2 kg
    "fillet ayam": (52000, 14000, 16000),
    "sayap ayam": (36000, 4500, 14000),
    "ceker ayam": (26000, 1500, 10000),
    "ati ampela": (30000, 3000, 10000),
    "telur": (28000, 2000, 4000),          # ~2rb/butir
    "telur puyuh": (35000, 500, 6000),
    "telur asin": (40000, 4000, 8000),
    "tahu": (14000, 1000, 5000),           # ~1rb/potong atau 5rb/bungkus
    "tempe": (16000, 5000, 5000),          # ~5rb/papan
    "bakso": (55000, 1200, 8000),
    "sosis": (60000, 2000, 6000),
    "kornet": (80000, 12000, 12000),

    # Sayuran
    "kangkung": (14000, 3500, 3500),
    "bayam": (14000, 3500, 3500),
    "brokoli": (32000, 8000, 7000),
    "kembang kol": (24000, 6000, 6000),
    "kol": (12000, 3000, 3000),
    "sawi hijau": (14000, 3500, 3500),
    "sawi putih": (14000, 4000, 4000),
    "pakcoy": (18000, 4000, 4000),
    "sawi": (14000, 3500, 3500),
    "wortel": (16000, 2000, 3000),
    "buncis": (20000, 3000, 3500),
    "kacang panjang": (16000, 3500, 3500),
    "terong": (15000, 2500, 4000),
    "tauge": (12000, 2000, 2500),
    "labu siam": (12000, 3000, 3000),
    "oyong": (14000, 3000, 3000),
    "pare": (15000, 3000, 3000),
    "daun singkong": (10000, 3000, 3000),
    "daun pepaya": (10000, 3000, 3000),
    "jagung manis": (12000, 3000, 3500),
    "jagung muda": (22000, 1000, 4000),
    "kentang": (18000, 2500, 4500),
    "tomat": (16000, 1500, 2000),
    "timun": (12000, 2000, 2500),
    "jamur tiram": (22000, 5000, 5000),
    "jamur kancing": (40000, 7000, 7000),
    "jamur kuping": (35000, 5000, 5000),
    "jamur enoki": (35000, 6000, 6000),
    "jamur": (25000, 5000, 5000),
    "petai": (50000, 5000, 6000),
    "jengkol": (35000, 6000, 7000),
    "nangka muda": (14000, 5000, 5000),
    "melinjo": (20000, 3000, 3000),
    "daun bawang": (20000, 1000, 1500),
    "seledri": (20000, 1000, 1000),
    "daun kemangi": (15000, 2000, 2000),

    # Bumbu segar
    "bawang merah": (38000, 350, 1500),    # ~350/siung
    "bawang putih": (38000, 350, 1500),
    "bawang bombay": (36000, 3000, 2500),
    "cabai rawit": (55000, 250, 1500),
    "cabai merah": (45000, 350, 1500),
    "cabai hijau": (35000, 300, 1200),
    "cabai": (45000, 300, 1500),
    "jahe": (30000, 500, 700),
    "kunyit": (20000, 400, 500),
    "lengkuas": (18000, 500, 500),
    "kencur": (35000, 500, 700),
    "kemiri": (50000, 400, 1000),
    "serai": (15000, 500, 700),
    "daun salam": (15000, 200, 400),
    "daun jeruk": (25000, 200, 500),
    "daun kunyit": (15000, 300, 400),
    "daun pandan": (15000, 300, 400),
    "jeruk nipis": (20000, 1000, 1000),
    "jeruk limau": (25000, 800, 800),
    "asam jawa": (30000, 500, 700),

    # Bumbu kering, saus & pantry (biaya per pemakaian di 1 resep)
    "garam": (8000, 200, 200),
    "gula": (17000, 300, 300),
    "gula merah": (22000, 1000, 1200),
    "merica": (120000, 500, 500),
    "ketumbar": (50000, 500, 500),
    "kaldu bubuk": (40000, 500, 500),
    "terasi": (60000, 1000, 1000),
    "tauco": (35000, 1500, 1500),
    "petis": (40000, 1500, 1500),
    "minyak goreng": (18000, 500, 1500),
    "minyak wijen": (90000, 1500, 1500),
    "margarin": (45000, 1000, 1500),
    "kecap manis": (35000, 800, 1200),
    "kecap asin": (35000, 700, 800),
    "kecap inggris": (45000, 1000, 1000),
    "saus tiram": (40000, 1200, 1500),
    "saus sambal": (35000, 800, 1000),
    "saus tomat": (30000, 800, 1000),
    "saus teriyaki": (45000, 1500, 2000),
    "santan": (40000, 4000, 4000),
    "tepung terigu": (14000, 500, 1500),
    "tepung maizena": (25000, 600, 1000),
    "tepung tapioka": (16000, 500, 1200),
    "tepung beras": (16000, 500, 1200),
    "tepung bumbu": (30000, 2500, 2500),
    "tepung roti": (28000, 1500, 2500),
    "kacang tanah": (32000, 3000, 3500),
    "kacang merah": (32000, 3500, 4000),
    "keju": (110000, 4000, 6000),
    "susu": (22000, 2500, 3500),
    "bihun": (20000, 3000, 3500),
    "soun": (28000, 3000, 3500),
    "mie": (20000, 3500, 3500),
    "kulit lumpia": (30000, 500, 4000),
    "kerupuk": (30000, 2000, 2500),
    "madu": (100000, 2000, 2500),
    "mayones": (50000, 1500, 2000),
    "cuka": (20000, 300, 300),
    "kayu manis": (80000, 500, 500),
    "cengkeh": (120000, 300, 500),
    "pala": (100000, 500, 500),
    "jinten": (80000, 400, 400),
    "kapulaga": (120000, 400, 500),
    "bunga lawang": (100000, 500, 500),
    "air": (0, 0, 0),
}

# Bahan dapur dasar yang biasanya dianggap murah / pelengkap kecil
SMALL_PANTRY = {
    "garam", "gula", "gula merah", "merica", "ketumbar", "kaldu bubuk",
    "minyak goreng", "kecap manis", "kecap asin", "saus tiram", "saus sambal",
    "saus tomat", "cuka", "daun salam", "daun jeruk", "serai", "lengkuas",
    "jahe", "kunyit", "kemiri", "kencur", "kayu manis", "cengkeh", "pala",
    "jinten", "kapulaga", "bunga lawang", "terasi", "asam jawa", "air",
}


# Precompile regex untuk normalisasi cepat
_COMPILED_SYNONYMS = [
    (canonical, [re.compile(r"\b" + re.escape(alias) + r"\b") for alias in aliases])
    for canonical, aliases in SYNONYM_MAP
]
_COMPILED_HEADERS = [re.compile(pat) for pat in HEADER_PATTERNS]
_COMPILED_VEG_TITLES = [re.compile(r"\b" + re.escape(kw) + r"\b") for kw in VEG_TITLE_KEYWORDS]


def is_section_header(line: str) -> bool:
    s = line.strip().lower()
    if not s or len(s) < 2:
        return True
    if s.endswith(":") or s.endswith("="):
        return True
    for pat in _COMPILED_HEADERS:
        if pat.match(s) and len(s.split()) <= 4 and not re.search(r"\d", s):
            return True
    return False


def parse_quantity_and_unit(line: str):
    """Ambil perkiraan jumlah dan satuan dari 1 baris bahan."""
    s = line.lower().replace("½", "0.5").replace("¼", "0.25").replace("¾", "0.75").replace("⅓", "0.33")
    s = re.sub(r"\([^)]*\)", " ", s)

    qty = None
    # Cek rentang seperti 2-3 atau 2 - 3
    m_range = re.search(r"(\d+(?:[.,]\d+)?)\s*[-–/]\s*(\d+(?:[.,]\d+)?)", s)
    if m_range:
        a = float(m_range.group(1).replace(",", "."))
        b = float(m_range.group(2).replace(",", "."))
        # Kalau bentuk pecahan misal 1/2 atau 1/4
        if "/" in m_range.group(0) and b != 0 and a < b:
            qty = a / b
        else:
            qty = (a + b) / 2.0
    else:
        m_num = re.search(r"(\d+(?:[.,]\d+)?)", s)
        if m_num:
            qty = float(m_num.group(1).replace(",", "."))
        elif "setengah" in s:
            qty = 0.5
        elif "seperempat" in s:
            qty = 0.25

    unit = None
    unit_patterns = [
        ("kg", r"\b(kg|kilogram)\b"),
        ("gram", r"\b(gram|gr|g)\b"),
        ("ons", r"\bons\b"),
        ("liter", r"\b(liter|ltr)\b"),
        ("ml", r"\b(ml|cc)\b"),
        ("ekor", r"\bekor\b"),
        ("papan", r"\b(papan|balok)\b"),
        ("ikat", r"\b(ikat|iket)\b"),
        ("bungkus", r"\b(bungkus|bks|sachet|sch|pack|pak)\b"),
        ("sdm", r"\b(sdm|sendok makan)\b"),
        ("sdt", r"\b(sdt|sendok teh)\b"),
        ("siung", r"\bsiung\b"),
        ("butir", r"\b(butir|btr)\b"),
        ("buah", r"\b(buah|bh|biji|potong|ptg|kotak|batang|btg|lembar|lbr|ruas)\b"),
    ]
    for uname, pat in unit_patterns:
        if re.search(pat, s):
            unit = uname
            break

    return qty, unit


def normalize_ingredient(raw_line: str) -> str:
    """Bersihkan 1 baris bahan menjadi nama bahan kanonik."""
    if is_section_header(raw_line):
        return ""

    s = raw_line.lower().strip()
    # Hapus isi kurung
    s = re.sub(r"\([^)]*\)", " ", s)
    # Hapus angka, pecahan, dan simbol
    s = re.sub(r"[0-9½¼¾⅓.,/:;\-\+\*\!\"\'#@&%=\[\]{}|\\<>?~`]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    if not s:
        return ""

    # Cocokkan langsung ke kamus sinonim dulu (lebih akurat untuk bahan utama & bumbu)
    for canonical, patterns in _COMPILED_SYNONYMS:
        for pat in patterns:
            if pat.search(s):
                return canonical

    # Fallback: hapus satuan dan kata persiapan
    tokens = s.split()
    unit_set = set(UNITS)
    prep_set = set(PREP_WORDS)
    clean_tokens = [t for t in tokens if t not in unit_set and t not in prep_set and len(t) > 1]
    res = " ".join(clean_tokens[:3]).strip()
    return res


def estimate_item_cost(raw_line: str, canonical: str) -> int:
    """Estimasi biaya 1 item bahan dalam Rupiah."""
    if not canonical or canonical == "air":
        return 0

    qty, unit = parse_quantity_and_unit(raw_line)
    price_kg, price_unit, price_default = PRICE_TABLE.get(canonical, (20000, 2000, 2500))

    # Jika tidak ada angka/satuan, pakai default
    if qty is None:
        return int(price_default)

    # Batasi angka ekstrem akibat typo (misal "5000" padahal maksudnya 500gr atau harga)
    if unit in ("gram", "ml"):
        qty = min(qty, 2000.0)
        est = (qty / 1000.0) * price_kg
    elif unit in ("kg", "liter"):
        qty = min(qty, 3.0)
        est = qty * price_kg
    elif unit == "ons":
        qty = min(qty, 20.0)
        est = (qty * 0.1) * price_kg
    elif unit == "ekor":
        qty = min(qty, 3.0)
        est = qty * price_unit
    elif unit in ("sdm", "sdt"):
        qty = min(qty, 15.0)
        mult = 1.0 if unit == "sdm" else 0.4
        if canonical in SMALL_PANTRY:
            est = qty * mult * max(200, price_unit * 0.6)
        else:
            est = qty * mult * 800
    elif unit == "bungkus":
        qty = min(qty, 5.0)
        if canonical == "santan":
            est = qty * 4000
        elif canonical in ("kaldu bubuk", "merica", "ketumbar", "terasi"):
            est = qty * 1000
        elif canonical in ("tahu", "tempe"):
            est = qty * 5000
        else:
            est = qty * max(1500, min(price_unit, 6000))
    elif unit in ("papan", "ikat"):
        qty = min(qty, 5.0)
        est = qty * price_unit
    elif unit in ("siung", "butir", "buah"):
        qty = min(qty, 30.0)
        if canonical == "ayam":
            # "4 potong ayam" bukan 4 ekor!
            est = qty * 3500
        elif canonical == "tempe" and unit == "buah" and qty > 3:
            # "10 potong tempe"
            est = qty * 700
        elif canonical == "tahu":
            est = qty * 1000
        else:
            est = qty * price_unit
    else:
        # Ada angka tanpa satuan jelas
        if canonical == "ayam":
            if qty > 20:  # kemungkinan gram
                est = (min(qty, 2000.0) / 1000.0) * price_kg
            elif qty <= 2:
                est = qty * 25000
            else:
                est = min(qty, 15) * 3500
        elif canonical in ("telur", "tahu"):
            est = min(qty, 20) * price_unit
        elif canonical in SMALL_PANTRY:
            est = min(qty, 10) * price_unit
        else:
            est = price_default

    # Clamp agar tidak ada harga aneh
    if canonical in SMALL_PANTRY:
        est = max(200, min(est, 6000))
    elif canonical in ("ayam", "fillet ayam", "sayap ayam", "ceker ayam", "ati ampela"):
        est = max(6000, min(est, 75000))
    else:
        est = max(500, min(est, 35000))

    return int(round(est / 100.0) * 100)


def parse_recipe_ingredients(raw_ingredients: str):
    """
    Parse kolom Ingredients (dipisah '--') menjadi:
    - clean_list: daftar bahan kanonik unik (urut sesuai kemunculan)
    - cost_map: dict {bahan_kanonik: estimasi_harga_rp}
    - raw_items: list baris bahan bersih (bukan header)
    """
    if not isinstance(raw_ingredients, str):
        return [], {}, []

    parts = [p.strip() for p in raw_ingredients.split("--") if p.strip()]
    clean_list = []
    cost_map = {}
    raw_items = []

    for part in parts:
        if is_section_header(part):
            continue
        raw_items.append(part)
        canon = normalize_ingredient(part)
        if not canon or canon == "air":
            continue
        cost = estimate_item_cost(part, canon)
        if canon not in cost_map:
            clean_list.append(canon)
            cost_map[canon] = cost
        else:
            # Jika muncul dua kali (misal di bahan & bumbu), akumulasi wajar
            cost_map[canon] = min(cost_map[canon] + int(cost * 0.5), 75000)

    return clean_list, cost_map, raw_items


def tag_bahan_utama(title: str, source_cats: set, clean_ingredients: list) -> list:
    """Tentukan tag bahan utama dari 5 kategori target: ayam, tahu, tempe, sayur, telur."""
    t = str(title).lower()
    ing_set = set(clean_ingredients)
    tags = set()

    # 1. Tag dari sumber file & judul untuk protein inti
    for cat in ("ayam", "tahu", "tempe", "telur"):
        if cat in source_cats:
            tags.add(cat)
        elif re.search(r"\b" + cat + r"\b", t):
            tags.add(cat)

    # Handle variasi nama ayam & telor di judul
    if any(w in t for w in ("ceker", "ati ampela", "chicken", "fillet ayam")):
        tags.add("ayam")
    if "telor" in t or "dadar" in t or "ceplok" in t or "omelet" in t or "orak arik" in t:
        if "telur" in ing_set or "telur" in t or "telor" in t:
            tags.add("telur")

    # 2. Tag kategori sayur jika judul bertema sayur atau punya >= 2 jenis sayuran utama
    has_veg_title = any(pat.search(t) for pat in _COMPILED_VEG_TITLES)
    veg_count = len(ing_set.intersection(VEG_KEYWORDS))

    if has_veg_title or veg_count >= 2:
        tags.add("sayur")

    order = ["ayam", "tahu", "tempe", "sayur", "telur"]
    return [c for c in order if c in tags]


def normalize_user_ingredients(raw_list: list) -> list:
    """Normalisasi daftar bahan yang dipilih/diketik user."""
    out = []
    seen = set()
    for item in raw_list:
        if not item or not str(item).strip():
            continue
        # User bisa mengetik beberapa bahan sekaligus dipisah koma
        for sub in re.split(r"[,;\n]+", str(item)):
            sub = sub.strip()
            if not sub:
                continue
            canon = normalize_ingredient(sub)
            if canon and canon != "air" and canon not in seen:
                seen.add(canon)
                out.append(canon)
    return out
