"""Class names and actionable agronomic recommendations for PlantVillage (15 classes)."""

from __future__ import annotations

from typing import TypedDict


class DiseaseInfo(TypedDict):
    class_key: str
    display_name: str
    crop: str
    condition: str
    status: str  # "Healthy" or "Diseased"
    pathogen_type: str  # "None", "Fungal", "Bacterial", "Oomycete", "Viral", "Pest"
    severity: str  # "None", "Moderate", "High", "Critical"
    summary: str
    symptoms: list[str]
    immediate_actions: list[str]
    organic_treatment: list[str]
    chemical_treatment: list[str]
    prevention: list[str]


# Canonical alphabetical ordering matching Keras directory loaders & dataset_summary.json
CLASS_NAMES: list[str] = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]

DISEASE_DATABASE: dict[str, DiseaseInfo] = {
    "Pepper__bell___Bacterial_spot": {
        "class_key": "Pepper__bell___Bacterial_spot",
        "display_name": "Bell pepper — bacterial spot",
        "crop": "Bell pepper",
        "condition": "Bacterial spot",
        "status": "Diseased",
        "pathogen_type": "Bacterial (Xanthomonas spp.)",
        "severity": "High",
        "summary": (
            "Bacterial leaf spot spreads quickly in warm, humid weather and splashing rain, "
            "causing premature leaf drop and scabby lesions on fruit."
        ),
        "symptoms": [
            "Small, water-soaked spots on leaves that turn dark brown or black",
            "Yellow halos around older lesions with tattered or dry centers",
            "Raised, corky scabs on developing bell peppers",
        ],
        "immediate_actions": [
            "Prune and bag heavily infected lower leaves — do not compost them.",
            "Avoid working around wet plants to stop mechanical spread.",
            "Switch immediately from overhead watering to soil-level drip irrigation.",
        ],
        "organic_treatment": [
            "Apply fixed copper-based bactericide (e.g., copper hydroxide or copper octanoate) at label intervals.",
            "Tank-mix or rotate with Bacillus subtilis biofungicide/bactericide to reduce resistance.",
        ],
        "chemical_treatment": [
            "Copper hydroxide + mancozeb tank mix helps suppress copper-tolerant strains.",
            "Follow local agricultural extension guidelines and pre-harvest interval (PHI) labels.",
        ],
        "prevention": [
            "Plant certified disease-free seeds and resistant pepper cultivars.",
            "Rotate peppers and tomatoes out of the bed for at least 2–3 years.",
            "Space plants for airflow and sanitize pruning shears with 10% bleach or 70% alcohol.",
        ],
    },
    "Pepper__bell___healthy": {
        "class_key": "Pepper__bell___healthy",
        "display_name": "Bell pepper — healthy",
        "crop": "Bell pepper",
        "condition": "Healthy foliage",
        "status": "Healthy",
        "pathogen_type": "None",
        "severity": "None",
        "summary": (
            "No visible signs of bacterial spot or foliar stress were detected. "
            "Maintain consistent irrigation and scouting to keep the crop thriving."
        ),
        "symptoms": [
            "Uniform deep-green leaf coloration with intact margins",
            "No water-soaked lesions, chlorotic halos, or necrotic spots",
        ],
        "immediate_actions": [
            "No chemical or curative treatment required.",
            "Continue weekly scouting, checking leaf undersides for pests or early spots.",
        ],
        "organic_treatment": [
            "Optional preventive compost tea or neem oil only if pest pressure increases nearby.",
        ],
        "chemical_treatment": [
            "None recommended — avoid unnecessary spraying.",
        ],
        "prevention": [
            "Water at the base in the morning so leaves dry rapidly.",
            "Mulch around plants to minimize soil splash and conserve moisture.",
            "Maintain balanced calcium and potassium nutrition for strong cell walls.",
        ],
    },
    "Potato___Early_blight": {
        "class_key": "Potato___Early_blight",
        "display_name": "Potato — early blight",
        "crop": "Potato",
        "condition": "Early blight",
        "status": "Diseased",
        "pathogen_type": "Fungal (Alternaria solani)",
        "severity": "Moderate",
        "summary": (
            "Early blight targets older, stressed potato foliage first and creates classic "
            "concentric 'target-spot' rings that gradually reduce tuber yield."
        ),
        "symptoms": [
            "Dark brown lesions with concentric rings ('bullseye' pattern) on older leaves",
            "Yellowing tissue surrounding expanding spots",
            "Premature senescence and defoliation from the bottom of the canopy upward",
        ],
        "immediate_actions": [
            "Remove severely spotted lower leaves to lower fungal spore load.",
            "Irrigate at soil level early in the day rather than overhead.",
            "Check soil nitrogen and potassium levels — stressed plants succumb faster.",
        ],
        "organic_treatment": [
            "Spray copper octanoate or Bacillus subtilis on a 7–10 day preventive schedule.",
            "Apply sulfur-based or potassium bicarbonate protectants where permitted.",
        ],
        "chemical_treatment": [
            "Apply protectant fungicide such as chlorothalonil or mancozeb at early onset.",
            "For active progression, rotate with azoxystrobin or boscalid per label instructions.",
        ],
        "prevention": [
            "Use certified seed tubers and rotate away from solanaceous crops for 3 years.",
            "Eliminate cull piles and volunteer potato/tomato plants after harvest.",
            "Space rows generously to encourage rapid drying after dew or rain.",
        ],
    },
    "Potato___Late_blight": {
        "class_key": "Potato___Late_blight",
        "display_name": "Potato — late blight",
        "crop": "Potato",
        "condition": "Late blight",
        "status": "Diseased",
        "pathogen_type": "Oomycete (Phytophthora infestans)",
        "severity": "Critical",
        "summary": (
            "Late blight is a fast-moving, high-risk pathogen capable of destroying entire potato "
            "fields within days during cool, wet weather. Act immediately."
        ),
        "symptoms": [
            "Large, irregular pale-green to dark water-soaked blotches on leaf tips and edges",
            "White fuzzy growth on leaf undersides during cool, humid mornings",
            "Rapid stem blackening and firm, reddish-brown tuber rot",
        ],
        "immediate_actions": [
            "Isolate and destroy infected plants immediately — seal in bags before moving.",
            "Do NOT compost infected foliage or tubers.",
            "Alert nearby growers or your local agricultural extension service if widespread.",
        ],
        "organic_treatment": [
            "Fixed copper protectant sprays must be applied preventively before wet weather; organic options rarely stop established outbreaks.",
        ],
        "chemical_treatment": [
            "Apply targeted oomycete fungicides (e.g., mandipropamid, cymoxanil + mancozeb, or fluopicolide) immediately.",
            "Alternate FRAC mode-of-action groups every spray to avoid resistance; follow strict PHI labels.",
        ],
        "prevention": [
            "Plant late-blight-resistant varieties and certified disease-free seed tubers.",
            "Avoid overhead irrigation late in the afternoon and monitor local blight forecasts.",
            "Kill and remove vines 1–2 weeks before tuber harvest to prevent spore wash-down.",
        ],
    },
    "Potato___healthy": {
        "class_key": "Potato___healthy",
        "display_name": "Potato — healthy",
        "crop": "Potato",
        "condition": "Healthy foliage",
        "status": "Healthy",
        "pathogen_type": "None",
        "severity": "None",
        "summary": (
            "Your potato leaf looks healthy with no concentric early-blight lesions or "
            "water-soaked late-blight blotches."
        ),
        "symptoms": [
            "Even green leaf blade without necrotic rings or mildew fuzz",
            "Strong leaflet turgor and clean veins",
        ],
        "immediate_actions": [
            "No fungicide needed right now.",
            "Monitor cool, damp weather forecasts closely for late-blight risk alerts.",
        ],
        "organic_treatment": [
            "Preventive copper or Bacillus subtilis only when regional blight alerts are active.",
        ],
        "chemical_treatment": [
            "None required.",
        ],
        "prevention": [
            "Hill soil around stems to shield developing tubers from spores and sunlight.",
            "Water deeply at the soil line in morning hours.",
            "Inspect leaf undersides weekly during humid spells.",
        ],
    },
    "Tomato_Bacterial_spot": {
        "class_key": "Tomato_Bacterial_spot",
        "display_name": "Tomato — bacterial spot",
        "crop": "Tomato",
        "condition": "Bacterial spot",
        "status": "Diseased",
        "pathogen_type": "Bacterial (Xanthomonas spp.)",
        "severity": "High",
        "summary": (
            "Bacterial spot thrives in warm, rainy weather, spotting leaves, stems, and fruit. "
            "Managing moisture and sanitation is key to slowing its spread."
        ),
        "symptoms": [
            "Tiny dark brown/black water-soaked specks (<3 mm) across leaves",
            "Spots may coalesce into large blighted patches with yellow halos",
            "Raised, rough dark scabs on green tomato fruits",
        ],
        "immediate_actions": [
            "Remove infected lower branches carefully and dispose of them off-site.",
            "Stop overhead watering and avoid handling wet plants.",
            "Sanitize stakes, cages, and shears between plants.",
        ],
        "organic_treatment": [
            "Apply copper-based bactericides early as a protectant before rainfall.",
            "Combine with Bacillus amyloliquefaciens or B. subtilis biopesticides for improved suppression.",
        ],
        "chemical_treatment": [
            "Copper hydroxide tank-mixed with mancozeb (where legally labeled) outperforms copper alone.",
            "Follow local agricultural extension recommendations and pre-harvest intervals.",
        ],
        "prevention": [
            "Start with hot-water-treated or certified pathogen-free seed.",
            "Stake and prune tomatoes for open airflow and apply thick organic mulch.",
            "Rotate out of tomatoes and peppers for 2–3 years.",
        ],
    },
    "Tomato_Early_blight": {
        "class_key": "Tomato_Early_blight",
        "display_name": "Tomato — early blight",
        "crop": "Tomato",
        "condition": "Early blight",
        "status": "Diseased",
        "pathogen_type": "Fungal (Alternaria solani / A. tomatophila)",
        "severity": "Moderate",
        "summary": (
            "Early blight is one of the most common tomato fungal diseases, beginning on lower "
            "leaves with concentric dark rings and moving upward over the season."
        ),
        "symptoms": [
            "Brown to black circular spots with concentric 'target' rings",
            "Surrounding yellowing that causes lower leaves to dry and drop",
            "Dark sunken leathery spots near the stem end of fruits in severe cases",
        ],
        "immediate_actions": [
            "Prune off the bottom 12 inches of affected foliage to reduce soil-splashed spores.",
            "Apply straw or shredded-leaf mulch under plants to block soil splash.",
            "Dispose of diseased clippings in trash bags — never compost.",
        ],
        "organic_treatment": [
            "Apply liquid copper fungicide or Bacillus subtilis spray every 7–10 days.",
            "Potassium bicarbonate sprays help inhibit new fungal spore germination.",
        ],
        "chemical_treatment": [
            "Apply chlorothalonil or mancozeb as a first-line protectant fungicide.",
            "Rotate with azoxystrobin or difenoconazole if disease pressure remains high.",
        ],
        "prevention": [
            "Choose early-blight-tolerant cultivars (e.g., Mountain Magic, Defiant).",
            "Water strictly at the base in the morning and fertilize adequately.",
            "Rotate tomato beds every 3 years and remove all end-of-season debris.",
        ],
    },
    "Tomato_Late_blight": {
        "class_key": "Tomato_Late_blight",
        "display_name": "Tomato — late blight",
        "crop": "Tomato",
        "condition": "Late blight",
        "status": "Diseased",
        "pathogen_type": "Oomycete (Phytophthora infestans)",
        "severity": "Critical",
        "summary": (
            "Late blight is an aggressive, airborne pathogen that destroys tomato leaves, stems, "
            "and fruit rapidly during cool, humid, or rainy periods."
        ),
        "symptoms": [
            "Large greasy, gray-green to dark-brown blotches expanding rapidly on leaves",
            "Delicate white downy growth on the underside of lesions in moist conditions",
            "Firm, dark bronze-brown patches on green or ripening tomatoes",
        ],
        "immediate_actions": [
            "Immediately remove and bag severely infected plants to prevent airborne spread.",
            "Remove nearby infected potato plants if growing in the same area.",
            "Stop overhead irrigation and maximize spacing/airflow.",
        ],
        "organic_treatment": [
            "Preventive fixed copper spray can protect healthy adjacent plants before wet weather.",
            "Once heavy infection sets in, removal is usually necessary in organic setups.",
        ],
        "chemical_treatment": [
            "Apply oomycete-specific fungicides (mandipropamid, cymoxanil + mancozeb, or chlorothalonil protectant).",
            "Rotate active ingredients by FRAC code and adhere strictly to label PHI.",
        ],
        "prevention": [
            "Select resistant tomato hybrids (e.g., Iron Lady, Mountain Magic, Legend).",
            "Check local late-blight forecast maps during cool, wet weather.",
            "Destroy all plant residues promptly after harvest; never compost them.",
        ],
    },
    "Tomato_Leaf_Mold": {
        "class_key": "Tomato_Leaf_Mold",
        "display_name": "Tomato — leaf mold",
        "crop": "Tomato",
        "condition": "Leaf mold",
        "status": "Diseased",
        "pathogen_type": "Fungal (Passalora fulva / Fulvia fulva)",
        "severity": "Moderate",
        "summary": (
            "Tomato leaf mold flourishes in humid greenhouses, high tunnels, and poorly "
            "ventilated gardens when relative humidity exceeds 85%."
        ),
        "symptoms": [
            "Pale green to bright yellow blotches on upper leaf surfaces",
            "Olive-green to grayish-purple velvety mold patches directly underneath the spots",
            "Leaves eventually curl, wither, and drop prematurely",
        ],
        "immediate_actions": [
            "Increase ventilation immediately — open greenhouse vents and add circulating fans.",
            "Prune dense lower foliage to improve airflow and lower humidity below 85%.",
            "Water early in the morning at the root zone only.",
        ],
        "organic_treatment": [
            "Apply copper hydroxide or potassium bicarbonate to protect healthy foliage.",
            "Ensure thorough coverage on leaf undersides where sporulation occurs.",
        ],
        "chemical_treatment": [
            "Protectant fungicides such as chlorothalonil or mancozeb can slow spread.",
            "In commercial tunnels, rotate with labeled fungicides (e.g., azoxystrobin or cyprodinil/fludioxonil).",
        ],
        "prevention": [
            "Choose leaf-mold-resistant (Cf-gene) greenhouse tomato cultivars.",
            "Disinfect greenhouse structures and stakes between growing seasons.",
            "Avoid crowding plants and use drip irrigation exclusively.",
        ],
    },
    "Tomato_Septoria_leaf_spot": {
        "class_key": "Tomato_Septoria_leaf_spot",
        "display_name": "Tomato — septoria leaf spot",
        "crop": "Tomato",
        "condition": "Septoria leaf spot",
        "status": "Diseased",
        "pathogen_type": "Fungal (Septoria lycopersici)",
        "severity": "High",
        "summary": (
            "Septoria leaf spot spreads quickly from soil splash during warm, wet weather, "
            "stripping lower leaves and exposing fruit to sunscald."
        ),
        "symptoms": [
            "Numerous small circular spots (2–5 mm) with dark brown borders and gray/tan centers",
            "Tiny black pinpoint fruiting bodies (pycnidia) visible in spot centers",
            "Severe bottom-up yellowing and leaf drop while fruit remains mostly unspotted",
        ],
        "immediate_actions": [
            "Strip and bag infected lower leaves immediately, wiping tools between plants.",
            "Add a thick barrier of clean mulch over bare soil to stop splash transmission.",
            "Water solely at the base in the morning.",
        ],
        "organic_treatment": [
            "Spray fixed copper fungicide or Bacillus subtilis every 7–10 days during wet periods.",
            "Reapply after heavy rain according to label directions.",
        ],
        "chemical_treatment": [
            "Chlorothalonil or mancozeb applied thoroughly (including leaf undersides) is the standard control.",
            "Rotate with azoxystrobin or pyraclostrobin to prevent fungicide resistance.",
        ],
        "prevention": [
            "Rotate out of tomatoes for 2–3 years and control solanaceous weeds (e.g., nightshade).",
            "Stake and prune plants early so leaves never touch bare soil.",
            "Clear and discard all tomato debris at season's end.",
        ],
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "class_key": "Tomato_Spider_mites_Two_spotted_spider_mite",
        "display_name": "Tomato — two-spotted spider mite",
        "crop": "Tomato",
        "condition": "Spider mite infestation",
        "status": "Diseased",
        "pathogen_type": "Pest (Tetranychus urticae)",
        "severity": "Moderate",
        "summary": (
            "Two-spotted spider mites explode in hot, dry, dusty conditions, sucking chlorophyll "
            "from leaf undersides and spinning fine webbing across shoots."
        ),
        "symptoms": [
            "Fine yellow or pale stippling/speckling across upper leaf surfaces",
            "Bronzed, dry, or crispy leaves under heavy feeding pressure",
            "Delicate silky webbing on leaf undersides and between stems",
        ],
        "immediate_actions": [
            "Spray the undersides of infested leaves with a strong jet of plain water to dislodge mites.",
            "Prune and bag heavily webbed shoots before mites drift to neighbors.",
            "Avoid broad-spectrum pyrethroid insecticides — they kill beneficial predators and worsen outbreaks.",
        ],
        "organic_treatment": [
            "Apply insecticidal soap, cold-pressed neem oil, or horticultural oil directly to leaf undersides.",
            "Introduce predatory mites (Phytoseiulus persimilis or Neoseiulus californicus) in gardens or greenhouses.",
        ],
        "chemical_treatment": [
            "If severe, use a targeted miticide (e.g., abamectin, spiromesifen, or bifenazate) per label instructions.",
            "Rotate miticide modes of action because spider mites develop resistance rapidly.",
        ],
        "prevention": [
            "Keep plants well-irrigated and reduce dusty pathways near beds.",
            "Inspect leaf undersides with a hand lens during hot, dry weeks.",
            "Encourage beneficial insects such as lady beetles and lacewings.",
        ],
    },
    "Tomato__Target_Spot": {
        "class_key": "Tomato__Target_Spot",
        "display_name": "Tomato — target spot",
        "crop": "Tomato",
        "condition": "Target spot",
        "status": "Diseased",
        "pathogen_type": "Fungal (Corynespora cassiicola)",
        "severity": "Moderate",
        "summary": (
            "Target spot causes small pinpoint specks that expand into ringed brown lesions on "
            "leaves, stems, and fruit during warm, humid seasons."
        ),
        "symptoms": [
            "Small dark brown lesions expanding into light-brown ringed spots with yellow halos",
            "Spots often merge, producing large necrotic blotches and premature leaf drop",
            "Sunken circular brown lesions on green or ripe fruit",
        ],
        "immediate_actions": [
            "Remove infected lower leaves and keep the canopy thinned for steady airflow.",
            "Switch to base-level drip irrigation and mulch beneath plants.",
        ],
        "organic_treatment": [
            "Protectant copper sprays and Bacillus subtilis help suppress early infection.",
            "Remove plant debris diligently to limit spore survival.",
        ],
        "chemical_treatment": [
            "Apply chlorothalonil or mancozeb protectant fungicides at first detection.",
            "Rotate with fluxapyroxad/pyraclostrobin or azoxystrobin where labeled.",
        ],
        "prevention": [
            "Rotate fields away from tomatoes and cucurbits for at least 2 years.",
            "Provide generous plant spacing and good drainage.",
            "Control weeds around field borders that can harbor the fungus.",
        ],
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "class_key": "Tomato__Tomato_YellowLeaf__Curl_Virus",
        "display_name": "Tomato — yellow leaf curl virus (TYLCV)",
        "crop": "Tomato",
        "condition": "Yellow leaf curl virus",
        "status": "Diseased",
        "pathogen_type": "Viral (TYLCV, whitefly-transmitted)",
        "severity": "Critical",
        "summary": (
            "TYLCV is an incurable viral disease transmitted by silverleaf whiteflies (Bemisia tabaci). "
            "Controlling the insect vector and removing infected plants promptly protects the rest of the crop."
        ),
        "symptoms": [
            "Severe upward curling and cupping of young leaves",
            "Bright yellowing along leaf margins and between veins",
            "Stunted, bushy plant growth with flower drop and minimal fruit set",
        ],
        "immediate_actions": [
            "Bag and remove infected plants immediately — viruses cannot be cured with fungicides.",
            "Hang yellow sticky traps to monitor and capture whitefly vectors.",
            "Inspect surrounding tomatoes, peppers, and weeds for whiteflies on leaf undersides.",
        ],
        "organic_treatment": [
            "Control whiteflies using insecticidal soap, neem oil, or Beauveria bassiana sprays.",
            "Protect young transplants with fine insect-exclusion netting (50-mesh).",
        ],
        "chemical_treatment": [
            "No chemical cures the virus itself; target whitefly vectors with labeled selective insecticides (e.g., pyriproxyfen, spiromesifen, or acetamiprid) rotated by mode of action.",
        ],
        "prevention": [
            "Plant TYLCV-resistant tomato varieties (e.g., Tygress, Shanty, Bella Rosa).",
            "Use reflective silver mulches to deter incoming whiteflies.",
            "Maintain a host-free period and control broadleaf weeds near growing areas.",
        ],
    },
    "Tomato__Tomato_mosaic_virus": {
        "class_key": "Tomato__Tomato_mosaic_virus",
        "display_name": "Tomato — mosaic virus (ToMV)",
        "crop": "Tomato",
        "condition": "Tomato mosaic virus",
        "status": "Diseased",
        "pathogen_type": "Viral (Tobamovirus, contact-transmitted)",
        "severity": "High",
        "summary": (
            "Tomato mosaic virus is extremely stable and spreads easily through hands, tools, "
            "stakes, and infected seed. There is no cure — strict sanitation stops it."
        ),
        "symptoms": [
            "Mottled light-green and dark-green mosaic pattern across leaf blades",
            "Narrowed, distorted, or fern-like leaflets and stunted plant vigor",
            "Uneven ripening or internal browning inside tomato fruits",
        ],
        "immediate_actions": [
            "Pull, bag, and destroy infected plants without brushing against healthy plants.",
            "Wash hands thoroughly with soap and water (or milk protein solution) after handling.",
            "Disinfect pruning tools, stakes, and trays with 10% trisodium phosphate (TSP) or 20% non-fat dry milk solution.",
        ],
        "organic_treatment": [
            "No organic spray cures viral infections; strict roguing and sanitation are the only effective controls.",
        ],
        "chemical_treatment": [
            "Fungicides and insecticides do NOT cure ToMV; do not spray chemicals for the virus.",
        ],
        "prevention": [
            "Grow ToMV-resistant tomato cultivars (marked 'Tm' or 'ToMV' on seed packets).",
            "Avoid using tobacco products near tomato plants (related tobamoviruses hitchhike on hands).",
            "Purchase certified virus-free seeds and start in sterile potting mix.",
        ],
    },
    "Tomato_healthy": {
        "class_key": "Tomato_healthy",
        "display_name": "Tomato — healthy",
        "crop": "Tomato",
        "condition": "Healthy foliage",
        "status": "Healthy",
        "pathogen_type": "None",
        "severity": "None",
        "summary": (
            "This tomato leaf appears vibrant and healthy with no visible fungal lesions, "
            "bacterial specks, mite stippling, or viral mottling."
        ),
        "symptoms": [
            "Rich, uniform green color with smooth, uncurled margins",
            "Absence of spots, concentric rings, webbing, or mosaic patterns",
        ],
        "immediate_actions": [
            "No treatment required — keep up your current care routine.",
            "Continue weekly leaf inspections (top and bottom surfaces).",
        ],
        "organic_treatment": [
            "Optional preventive mulch and balanced organic feeding.",
        ],
        "chemical_treatment": [
            "None recommended.",
        ],
        "prevention": [
            "Water consistently at the soil base in the morning to avoid cracking and blight.",
            "Prune lower suckers and leaves touching soil as plants mature.",
            "Rotate tomato beds annually with non-solanaceous crops.",
        ],
    },
}


def get_disease_info(class_key: str) -> DiseaseInfo:
    """Return structured agronomic details for a given PlantVillage class key."""
    if class_key in DISEASE_DATABASE:
        return DISEASE_DATABASE[class_key]
    return {
        "class_key": class_key,
        "display_name": class_key.replace("___", " — ").replace("_", " "),
        "crop": class_key.split("_")[0],
        "condition": class_key,
        "status": "Healthy" if "healthy" in class_key.lower() else "Diseased",
        "pathogen_type": "Unknown",
        "severity": "None" if "healthy" in class_key.lower() else "Moderate",
        "summary": "Review the leaf closely and consult local agricultural extension resources.",
        "symptoms": ["Visual inspection recommended."],
        "immediate_actions": ["Isolate affected foliage until diagnosis is confirmed."],
        "organic_treatment": ["Use gentle preventive practices while confirming the cause."],
        "chemical_treatment": ["Do not apply chemicals without a confirmed diagnosis."],
        "prevention": ["Maintain good airflow, drip irrigation, and crop rotation."],
    }


def get_severity_badge_color(severity: str) -> str:
    """Map severity labels to Streamlit badge colors."""
    return {
        "None": "green",
        "Moderate": "orange",
        "High": "red",
        "Critical": "violet",
    }.get(severity, "gray")
