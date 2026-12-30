"""Roman Urdu spelling normalisation and a potato-domain glossary.

VARIANTS maps each canonical Roman Urdu spelling to common variants seen in
informal writing. GLOSSARY maps canonical Roman Urdu / Urdu-script terms to
English, and is given to the translator in R4. Extend both while writing the
benchmark: every new spelling you use should appear here.
"""
import re

VARIANTS = {
    "aloo": ["alo", "aalloo", "aallu", "alloo", "allo", "allu", "aallo", "alu", "aaloo", "aalu", "allu", "aloo'on", "aloon", "aluon", "aaluon"],
    "patte": ["paton", "paty", "patty", "pattoon", "patton", "patto", "pattay", "pattey", "pate", "paty", "pattai", "patay", "patton", "pattoun", "patton"],
    "patta": ["pata", "pataa"],
    "paudhe": ["pauday", "pauda", "pauday", "paudhay", "podhe", "poday", "podey", "poudhe", "pody", "paudon", "podon"],
    "dhabbe": ["dhabbay", "dhabbey", "dhabay", "dhabe", "dhabey", "dabbe", "dhaby"],
    "bimari": ["beemari", "bemari", "bimaari", "beemaari", "bemaari"],
    "keera": ["keeray", "keerray", "keerra", "kira", "kida", "keeda", "keeray", "keeray", "kirray", "keede"],
    "jhulsa": ["jhulsaa", "jhulssa", "jhulsao", "jhulsau"],
    "phaphoondi": ["phaphundi", "phaphoondi", "pupondi", "phaphondi", "fafondi", "phapoondi"],
    "jarein": ["jar", "jarr", "jad", "jaroon", "jarron", "jaren", "jarain", "jarrein", "jarain", "jado", "jaron"],
    "tana": ["tanaa", "tanay", "tane", "taney"],
    "mitti": ["mitty", "matti", "miti"],
    "spray": ["sprey", "spre", "isprey", "ispray"],
    "dawai": ["dawa", "dawaai", "dvai", "dwai", "dawayi"],
    "zameen": ["zamin", "zameen", "zmeen", "zamen"],
    "fasal": ["fasl", "fasaal", "fasl"],
    "beej": ["bij", "beej", "beeg"],
    "godam": ["godaam", "godown", "gudam"],
    "bhoora": ["bhooray", "bhoori", "bhooray", "bhura", "bhoray", "bhure", "bhoore", "brown"],
    "kala": ["kali", "black", "kaly", "kalay", "kaala", "kaale", "kale", "kaly", "kaali"],
    "safaid": ["safed", "sufaid", "sufed", "safaid", "safayd"],
    "peela": ["pelly", "pelay", "pele", "peelay", "pily", "peely", "pila", "peelay", "peele", "pele", "peeli"],
    "sabz": ["sabaz", "sbz"],
    "murjha": ["murjh", "murja", "murjhaa", "murjhaa", "murjhana", "murjhaye", "murjhay", "murjhaa rahe"],
    "sar": ["sarr", "sarna", "sarr gaye", "sar gaye", "sarrha"],
    "kaise": ["kaisay", "kese", "kesay", "kaisey", "kaise"],
    "kya": ["kia", "kiya", "kyaa", "kyya"],
    "hai": ["hn", "hy", "h", "he", "hay", "hy", "hain", "hein"],
    "mein": ["me", "men", "mai", "mien"],
    "nahi": ["nhn", "ni", "nahin", "nai", "nhi", "nahee"],
    "bachao": ["bachaao", "bachaw", "bachav"],
    "ilaj": ["ilaaj", "elaj", "ilaj"],
    "mausam": ["mosam", "mousam", "mausum"],
    "baarish": ["barish", "baarsh", "barsh"],
    "nami": ["namee", "nmi"],
    "se": ["sy", "sey", "say"],
    "zyada": ["ziada", "ziyada", "zayada", "zada", "zyda"],
    "lagaein": ["lagain", "lagaen", "lagayn", "lagain", "lagayen"],
    "istemal": ["istimal", "istamal", "istemaal", "istmal"],
    "kab": ["kb", "kub"],
    "karein": ["kren", "krein", "karen", "krain"],
    "theek": ["thek", "thik", "theekk"],
    "paani": ["pani", "paanee"],
    "kam": ["km"],
    "growth": ["groth", "grothh", "growt"],
    "potash": ["postash", "potas", "pootash", "potassh"],
    "urea": ["uria", "yuria", "yooria"],
    "faida": ["faeda", "fayda", "faiyda", "fida"],
    "healthy": ["helthy", "helty"],
    "masla": ["msla", "masala", "maslah", "mas'la", "issue", "problem", "prblm"],
    "nishan": ["nishaan", "nishanat", "nshan", "nisan"],
    "wajah": ["waja", "wjah", "wja", "waje"],
    "par": ["py", "pe", "pr", "pay", "per"],
    "ke": ["k", "ky", "kay"],
    "rahe": ["rhy", "rahy", "rahay", "rhe", "rhay", "rha", "raha", "rahi", "rhi"],
    "sakti": ["skti", "sakty", "sakta", "skta", "sakte", "skte"],
    "bara": ["bhara", "barra", "bada", "bra", "baray", "bray"],
    "size": ["saiz", "syze"],
    "chilka": ["chilkay", "chilke", "chilkon", "chhilka", "chhilkay"],
    "tela": ["teela", "tella", "telay", "tilay", "teelay", "telon", "tele"],
    "suraakh": ["surakh", "sorakh", "suraakh"],
    "agaiti jhulsa": ["ageti jhulsa", "agaiti jhulsa", "agheti jhulsa"],
    "pichheti jhulsa": ["pichaiti jhulsa", "pichayti jhulsa", "pichhti jhulsa", "pacheti jhulsa"],
    "gehra": ["gehre", "gehray", "gehraay", "gehrey", "gehra"],
    "geela": ["geelay", "geele", "gilay", "geeli", "gela"],
    "nichli": ["nichlay", "neechli"],
    "jhuriyan": ["jhurian", "jhurriyan"],
    "khokhla": ["khokhle", "khokhlay", "khokhli"],
    "sikur": ["sikar", "sikarr", "sukar"],
    "canker": ["kanker", "cancr", "kenkar"],
    "black scurf": ["black scarf", "black skurf", "blek scurf"],
    "common scab": ["common skab", "kaman scab"],
    "blackleg": ["black leg", "black-leg", "blek leg"],
    "bacterial wilt": ["bacterial wiltt", "bactirial wilt", "bacteria wilt"],
    "brown rot": ["brownrott", "braun rot"],
    "tuber": ["tubers", "toober", "tubr"],
    "guthliyan": ["guthliaan", "guthliya", "gutliyan"],
    "surangen": ["surangain", "surang", "suraangen"],
    "khurdara": ["khurdure", "khurdaray", "khurduray", "khurdra"],
    "lasdar": ["lasdaar", "chipchipa", "chip chipa"],
    "tasdeeq": ["tasdeek", "tasdiq"],
    "aabpashi": ["abpashi", "pani lagana"],
    "tadarak": ["tadarruk", "tadaruk"],
    "muqawim": ["muqawam"],
    "iqsaam": ["aqsam", "iqsam"],
    "mineral oil": ["minral oil", "mineral oyl"],
    "cyst nematode": ["sist nematode", "cyst nematod"],
    "tuber moth": ["toober moth"],
    "leafroll": ["leaf roll", "leaf-rol"],
}

_LOOKUP = {}
for canon, vs in VARIANTS.items():
    for v in vs + [canon]:
        _LOOKUP[v.lower()] = canon

GLOSSARY = {
    "aloo": "potato", "patte": "leaves", "patta": "leaf", "paudhe": "plants",
    "dhabbe": "spots/patches", "bimari": "disease", "keera": "insect/pest",
    "jhulsa": "blight", "agaiti jhulsa": "early blight", "pichheti jhulsa": "late blight",
    "phaphoondi": "mould/fungus", "jarein": "roots", "tana": "stem", "mitti": "soil",
    "dawai": "pesticide/medicine", "zameen": "field/land", "fasal": "crop",
    "beej": "seed", "godam": "storage", "bhoora": "brown", "kala": "black",
    "safaid": "white", "peela": "yellow", "sabz": "green", "murjha": "wilting",
    "sar": "rotting", "suraakh": "holes", "ilaj": "treatment/control",
    "bachao": "prevention", "mausam": "weather", "baarish": "rain", "nami": "moisture/humidity",
    "tela": "aphid", "sundi": "caterpillar/larva",
    "آلو": "potato", "پتے": "leaves", "پودے": "plants", "دھبے": "spots", "بیماری": "disease",
    "جھلسا": "blight", "اگیتی جھلسا": "early blight", "پچھیتی جھلسا": "late blight",
    "پھپھوندی": "mould/fungus", "جڑیں": "roots", "تنا": "stem", "مٹی": "soil",
    "دوائی": "pesticide", "سپرے": "spray", "بیج": "seed", "گودام": "storage",
    "zyada": "too much/more", "lagaein": "apply", "istemal": "use", "kab": "when", "theek": "fine/okay",
    "paani": "water/irrigation", "kam": "less", "growth": "growth", "potash": "potash (potassium fertilizer)",
    "urea": "urea (nitrogen fertilizer)", "faida": "benefit", "healthy": "healthy", "tela": "aphid", "masla": "problem", "nishan": "marks/spots", "wajah": "cause/reason", "bara": "big/large", "size": "size",
    "gehra": "dark/deep", "geela": "wet", "nichli": "lower/underside", "jhuriyan": "wrinkles",
    "khokhla": "hollow", "sikur": "shrinking", "canker": "canker", "black scurf": "black scurf",
    "common scab": "common scab", "blackleg": "blackleg", "bacterial wilt": "bacterial wilt",
    "brown rot": "brown rot", "tuber": "tuber", "guthliyan": "small round nodules/cysts",
    "surangen": "tunnels", "khurdara": "rough", "lasdar": "slimy", "tasdeeq": "confirmation/diagnosis",
    "aabpashi": "irrigation", "tadarak": "control/management", "muqawim": "resistant",
    "iqsaam": "varieties", "mineral oil": "mineral oil", "cyst nematode": "potato cyst nematode",
    "tuber moth": "potato tuber moth", "leafroll": "leafroll virus", "beet": "droppings/frass",
    "chilka": "skin/peel", "khaad": "fertilizer", "katai": "harvest", "khet": "field",
    "mitti charhana": "hilling (earthing up)", "jarsooma": "pathogen/microbe",
    "پتوں": "leaves", "جڑوں": "roots", "آلوؤں": "potatoes", "بھورے": "brown", "بھوری": "brown",
    "کالے": "black", "سفید": "white", "سبز": "green", "گیلے": "wet", "گلابی": "pink",
    "سسٹ نیماٹوڈ": "potato cyst nematode", "ٹبر موتھ": "potato tuber moth", "لیف رول": "leafroll virus",
    "بلیک لیگ": "blackleg", "بلیک اسکرَف": "black scurf", "کامن اسکیب": "common scab",
    "بیکٹیریل وِلٹ": "bacterial wilt", "خشک سڑن": "dry rot", "ٹبر": "tuber", "چھلکے": "skin/peel",
    "گٹھلیاں": "small round nodules/cysts", "سرنگیں": "tunnels", "بیٹ": "droppings/frass",
    "لیس دار": "slimy", "مرجھا": "wilting", "کھاد": "fertilizer", "آبپاشی": "irrigation",
    "مٹی چڑھانے": "hilling (earthing up)", "مزاحم اقسام": "resistant varieties", "جرثومے": "pathogen/microbe",
    "تیلے": "aphids", "کیڑے": "insects/pests", "پھپھوندی": "mould/fungus",
    "کیڑا": "insect/pest", "تیلا": "aphid", "سنڈی": "caterpillar/larva", "سوراخ": "holes",
}

def normalise_roman(text: str) -> str:
    """Lower-case, collapse repeated letters beyond two, and map spelling variants to canonical forms."""
    t = text.lower()
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    # multi-word variants first
    for v in sorted(_LOOKUP, key=len, reverse=True):
        if " " in v:
            t = re.sub(rf"\b{re.escape(v)}\b", _LOOKUP[v], t)
    toks = re.findall(r"\w+|[^\w\s]", t, flags=re.UNICODE)
    return " ".join(_LOOKUP.get(x, x) for x in toks)

def glossary_hits(text: str) -> dict:
    """Glossary entries whose term appears in the (normalised) query."""
    t = text.lower()
    return {k: v for k, v in GLOSSARY.items() if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", t)}

if __name__ == "__main__":
    s = "Mere aaloo ke pattay par bhoray dhabay hain aur neechay safed phaphundi hai, kia ilaaj hai?"
    n = normalise_roman(s); print(n); print(glossary_hits(n))
    print(glossary_hits("میرے آلو کے پتے پر بھورے دھبے ہیں"))
