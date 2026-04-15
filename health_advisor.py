"""
Structured canine symptom triage for DogLens.

This module is intentionally conservative:
- it is not a diagnosis engine
- it does not prescribe medications or dosages
- it prioritizes red-flag escalation and vet-directed care
"""

from __future__ import annotations

from typing import Dict, List, Set


QUESTIONNAIRE = {
    "areas": [
        {"key": "injury", "label": "Injury / Mobility"},
        {"key": "skin", "label": "Skin / Allergy"},
        {"key": "stomach", "label": "Stomach / Digestion"},
        {"key": "ears_eyes", "label": "Ears / Eyes"},
        {"key": "breathing", "label": "Breathing / Cough"},
        {"key": "urinary", "label": "Urinary / Toilet Changes"},
        {"key": "behavior_neuro", "label": "Behavior / Neurologic"},
    ],
    "severity": [
        {"key": "mild", "label": "Mild"},
        {"key": "moderate", "label": "Moderate"},
        {"key": "severe", "label": "Severe"},
    ],
    "duration": [
        {"key": "today", "label": "Started today"},
        {"key": "days_1_3", "label": "1 to 3 days"},
        {"key": "days_4_plus", "label": "More than 3 days"},
        {"key": "recurrent", "label": "Keeps coming back"},
    ],
    "age_groups": [
        {"key": "puppy", "label": "Puppy"},
        {"key": "adult", "label": "Adult"},
        {"key": "senior", "label": "Senior"},
    ],
    "sex": [
        {"key": "male", "label": "Male"},
        {"key": "female", "label": "Female"},
        {"key": "unknown", "label": "Unknown / prefer not to say"},
    ],
    "neuter_status": [
        {"key": "neutered", "label": "Neutered / spayed"},
        {"key": "intact", "label": "Intact"},
        {"key": "unknown", "label": "Unknown"},
    ],
    "diet": [
        {"key": "regular", "label": "Regular diet, no recent change"},
        {"key": "recent_change", "label": "Recent food / treat change"},
        {"key": "sensitive", "label": "Known sensitive stomach / allergy diet"},
        {"key": "scavenger", "label": "Often scavenges / eats random things"},
    ],
    "environment": [
        {"key": "indoor", "label": "Mostly indoor"},
        {"key": "yard", "label": "Yard / neighborhood walks"},
        {"key": "park_hike", "label": "Park / trails / outdoor exposure"},
        {"key": "multi_pet", "label": "Multi-pet home / daycare exposure"},
    ],
    "triggers": [
        {"key": "none", "label": "No obvious trigger"},
        {"key": "jump_or_fall", "label": "Jump / fall / rough play"},
        {"key": "new_food", "label": "New food / treat / scavenging"},
        {"key": "heat_exercise", "label": "Heat / hard exercise"},
        {"key": "insect_bite", "label": "Insect bite / outdoor exposure"},
        {"key": "possible_toxin", "label": "Possible toxin / medication exposure"},
    ],
    "symptoms": {
        "injury": [
            {"key": "limping", "label": "Limping"},
            {"key": "not_weight_bearing", "label": "Will not put weight on a leg"},
            {"key": "swelling", "label": "Swelling"},
            {"key": "pain_when_touched", "label": "Pain when touched"},
            {"key": "cut_or_wound", "label": "Cut / wound / bleeding"},
            {"key": "back_pain", "label": "Back pain / hunched posture"},
        ],
        "skin": [
            {"key": "itching", "label": "Itching"},
            {"key": "paw_licking", "label": "Paw licking / chewing"},
            {"key": "red_skin", "label": "Red irritated skin"},
            {"key": "hives", "label": "Hives / raised bumps"},
            {"key": "hair_loss", "label": "Hair loss / thinning coat"},
            {"key": "hot_spot", "label": "Moist sore / hot spot"},
        ],
        "stomach": [
            {"key": "vomiting", "label": "Vomiting"},
            {"key": "diarrhea", "label": "Diarrhea"},
            {"key": "loss_of_appetite", "label": "Not eating normally"},
            {"key": "bloated_abdomen", "label": "Bloated / swollen belly"},
            {"key": "retching", "label": "Trying to vomit but little comes out"},
            {"key": "abdominal_pain", "label": "Abdominal pain / tense belly"},
        ],
        "ears_eyes": [
            {"key": "head_shaking", "label": "Head shaking"},
            {"key": "ear_odor", "label": "Bad ear odor"},
            {"key": "ear_discharge", "label": "Ear discharge"},
            {"key": "eye_redness", "label": "Red eye"},
            {"key": "eye_discharge", "label": "Eye discharge"},
            {"key": "squinting", "label": "Squinting / eye pain"},
        ],
        "breathing": [
            {"key": "cough", "label": "Coughing"},
            {"key": "rapid_breathing", "label": "Rapid breathing"},
            {"key": "wheezing", "label": "Wheezing / noisy breathing"},
            {"key": "exercise_intolerance", "label": "Struggles with activity"},
            {"key": "blue_or_pale_gums", "label": "Blue or pale gums"},
            {"key": "collapse", "label": "Collapse / fainting"},
        ],
        "urinary": [
            {"key": "straining_to_urinate", "label": "Straining to urinate"},
            {"key": "frequent_urination", "label": "Urinating very often"},
            {"key": "blood_in_urine", "label": "Blood in urine"},
            {"key": "accidents", "label": "Accidents in the house"},
            {"key": "excessive_thirst", "label": "Drinking much more water"},
            {"key": "cannot_urinate", "label": "Cannot pass urine"},
        ],
        "behavior_neuro": [
            {"key": "seizure", "label": "Seizure"},
            {"key": "disoriented", "label": "Disoriented / confused"},
            {"key": "head_tilt", "label": "Head tilt"},
            {"key": "weakness", "label": "Weakness / wobbliness"},
            {"key": "extreme_lethargy", "label": "Extreme lethargy"},
            {"key": "restless_pain", "label": "Restless / cannot get comfortable"},
        ],
    },
}

EMERGENCY_SIGNS = {
    "blue_or_pale_gums",
    "collapse",
    "seizure",
    "cannot_urinate",
    "retching",
    "bloated_abdomen",
}

CONDITION_PROFILES = [
    {
        "key": "soft_tissue_injury",
        "area": "injury",
        "label": "Soft-tissue injury or sprain",
        "symptoms": {"limping": 3, "swelling": 2, "pain_when_touched": 2},
        "triggers": {"jump_or_fall": 2},
        "summary": "This pattern can fit a strain, sprain, bruise, or other limb injury.",
        "home_care": [
            "Reduce activity and avoid jumping or running.",
            "Use leash walks only until a veterinarian says normal activity is safe.",
            "If there is swelling, discuss cold-pack use with your vet.",
        ],
        "avoid": [
            "Do not give ibuprofen, acetaminophen, naproxen, or other human pain medicines.",
            "Do not force stretching or intense massage after a fresh injury.",
        ],
        "vet_when": "If limping is moderate, swelling is visible, or signs last beyond 24 hours, arrange a veterinary exam.",
        "medication": "Pain medication should be chosen by a veterinarian after examining the injury.",
    },
    {
        "key": "fracture_or_spinal_issue",
        "area": "injury",
        "label": "Fracture, dislocation, or spinal injury concern",
        "symptoms": {"not_weight_bearing": 4, "back_pain": 4, "pain_when_touched": 2, "cut_or_wound": 1},
        "triggers": {"jump_or_fall": 3},
        "summary": "Not bearing weight, marked pain, or back pain raises concern for a more serious orthopedic or spinal problem.",
        "home_care": [
            "Keep movement to an absolute minimum.",
            "Use a flat board, blanket, or firm support if transport is needed.",
        ],
        "avoid": [
            "Do not manipulate the limb or back.",
            "Do not wait at home if the dog cannot bear weight or cries with handling.",
        ],
        "vet_when": "Same-day or emergency evaluation is recommended.",
        "medication": "Prescription pain control depends on exam findings and should not be improvised at home.",
    },
    {
        "key": "allergic_skin_disease",
        "area": "skin",
        "label": "Allergic skin disease or environmental irritation",
        "symptoms": {"itching": 3, "paw_licking": 3, "red_skin": 2, "hives": 2, "hair_loss": 1},
        "triggers": {"insect_bite": 1},
        "summary": "This pattern is commonly seen with allergies, irritation, or flare-ups of itchy skin disease.",
        "home_care": [
            "Prevent self-trauma from constant licking or scratching if possible.",
            "Rinse paws after outdoor exposure if environmental allergy is suspected.",
            "Check for fleas and recent grooming, detergent, or food changes.",
        ],
        "avoid": [
            "Do not use random human creams or essential oils.",
            "Do not start leftover antibiotics or steroids without veterinary direction.",
        ],
        "vet_when": "Book a vet visit soon if itching is moderate to severe, the skin is red or infected, or the problem keeps returning.",
        "medication": "Anti-itch medications, ear medications, or infection treatment should be selected by a veterinarian.",
    },
    {
        "key": "hot_spot_or_skin_infection",
        "area": "skin",
        "label": "Hot spot or secondary skin infection",
        "symptoms": {"hot_spot": 4, "red_skin": 2, "itching": 2, "hair_loss": 1},
        "triggers": {"insect_bite": 1},
        "summary": "A moist, painful, fast-growing skin lesion can fit a hot spot or superficial infection.",
        "home_care": [
            "Keep the dog from licking or chewing the area.",
            "Seek care quickly because these sores can enlarge fast.",
        ],
        "avoid": [
            "Avoid harsh cleaners, peroxide, alcohol, or tight bandaging.",
        ],
        "vet_when": "Same-day or next-day veterinary care is recommended.",
        "medication": "Topical or oral treatment depends on whether the lesion is infected and should come from a veterinarian.",
    },
    {
        "key": "dietary_upset",
        "area": "stomach",
        "label": "Dietary upset or uncomplicated gastroenteritis pattern",
        "symptoms": {"vomiting": 2, "diarrhea": 2, "loss_of_appetite": 1},
        "triggers": {"new_food": 2},
        "summary": "This pattern can happen after food indiscretion, diet changes, or a mild stomach upset.",
        "home_care": [
            "Offer fresh water and watch closely for dehydration.",
            "Ask your veterinarian whether a bland diet is appropriate for this dog.",
            "Monitor energy level, gum moisture, and whether vomiting continues.",
        ],
        "avoid": [
            "Do not give human anti-diarrheal or anti-nausea medications unless a veterinarian specifically says to.",
        ],
        "vet_when": "Seek veterinary advice sooner if your dog is a puppy, senior, has repeated vomiting, blood, pain, or worsening lethargy.",
        "medication": "GI medications should be chosen by a veterinarian based on age, hydration, and exam findings.",
    },
    {
        "key": "bloat_or_obstruction",
        "area": "stomach",
        "label": "Bloat, obstruction, or other emergency digestive problem",
        "symptoms": {"retching": 5, "bloated_abdomen": 5, "abdominal_pain": 3, "collapse": 4},
        "triggers": {"new_food": 1},
        "summary": "Trying to vomit without producing much, a swollen belly, or collapse can be a life-threatening emergency.",
        "home_care": [
            "Go to an emergency veterinarian immediately.",
        ],
        "avoid": [
            "Do not wait to see if it improves.",
            "Do not offer food, water, or oral medications on the way.",
        ],
        "vet_when": "Emergency now.",
        "medication": "Emergency stabilization and treatment must be handled by a veterinarian.",
    },
    {
        "key": "ear_inflammation",
        "area": "ears_eyes",
        "label": "Ear inflammation or infection pattern",
        "symptoms": {"head_shaking": 3, "ear_odor": 3, "ear_discharge": 4},
        "triggers": {"none": 0},
        "summary": "Head shaking, odor, and discharge commonly fit otitis externa or another painful ear problem.",
        "home_care": [
            "Keep the ear dry until your veterinarian examines it.",
            "Note whether symptoms affect one ear or both ears.",
        ],
        "avoid": [
            "Do not use leftover ear drops or home cleaners in a painful ear.",
        ],
        "vet_when": "Arrange a veterinary visit soon because ear problems are painful and often need medication chosen after examination.",
        "medication": "Ear medications should be prescribed after the ear drum and canal are examined.",
    },
    {
        "key": "eye_injury_or_irritation",
        "area": "ears_eyes",
        "label": "Eye irritation, infection, or corneal injury concern",
        "symptoms": {"eye_redness": 2, "eye_discharge": 2, "squinting": 4},
        "triggers": {"insect_bite": 1},
        "summary": "Squinting and eye pain can indicate a corneal injury or other eye problem that needs prompt care.",
        "home_care": [
            "Prevent rubbing at the eye if possible.",
        ],
        "avoid": [
            "Do not use human eye drops unless specifically instructed by a veterinarian.",
        ],
        "vet_when": "Same-day veterinary examination is recommended, especially if the eye is painful or kept closed.",
        "medication": "Eye medication should only be used after an eye exam because the wrong drop can make some injuries worse.",
    },
    {
        "key": "airway_or_heat_stress",
        "area": "breathing",
        "label": "Airway distress, heat stress, or serious breathing problem",
        "symptoms": {"rapid_breathing": 3, "wheezing": 4, "exercise_intolerance": 2, "blue_or_pale_gums": 5, "collapse": 5},
        "triggers": {"heat_exercise": 3},
        "summary": "Difficulty breathing, pale or blue gums, or collapse is an emergency.",
        "home_care": [
            "Move to a cool, quiet area while preparing immediate transport.",
        ],
        "avoid": [
            "Do not force exercise or continue activity.",
        ],
        "vet_when": "Emergency now.",
        "medication": "Breathing emergencies require immediate veterinary care, oxygen support, and directed treatment.",
    },
    {
        "key": "kennel_cough_like",
        "area": "breathing",
        "label": "Coughing / upper-airway irritation pattern",
        "symptoms": {"cough": 3, "exercise_intolerance": 1, "rapid_breathing": 1},
        "triggers": {"none": 0},
        "summary": "A cough can come from throat irritation, airway infection, heart disease, or other causes.",
        "home_care": [
            "Keep activity light until the dog is assessed.",
            "Note whether the cough is dry, wet, honking, or triggered by excitement.",
        ],
        "avoid": [
            "Do not give human cough medicines.",
        ],
        "vet_when": "Seek veterinary advice soon, and urgently if breathing is labored, energy drops, or gums look pale or blue.",
        "medication": "Cough treatment depends on the cause and should be chosen by a veterinarian.",
    },
    {
        "key": "uti_or_lower_urinary",
        "area": "urinary",
        "label": "Urinary tract irritation or infection pattern",
        "symptoms": {"frequent_urination": 3, "blood_in_urine": 3, "accidents": 2, "straining_to_urinate": 2},
        "triggers": {"none": 0},
        "summary": "Frequent urination, accidents, or blood can fit lower urinary tract disease.",
        "home_care": [
            "Make sure water is available.",
            "Track how often the dog urinates and whether only a few drops come out.",
        ],
        "avoid": [
            "Do not give leftover antibiotics.",
        ],
        "vet_when": "Schedule a veterinary exam soon, especially if there is pain, blood, or worsening straining.",
        "medication": "Treatment should be based on urine testing and a veterinary exam.",
    },
    {
        "key": "urinary_blockage",
        "area": "urinary",
        "label": "Urinary blockage emergency",
        "symptoms": {"cannot_urinate": 5, "straining_to_urinate": 4, "blood_in_urine": 2, "extreme_lethargy": 2},
        "triggers": {"none": 0},
        "summary": "Unable to urinate or repeated straining with little output can be an emergency.",
        "home_care": [
            "Go to an emergency veterinarian immediately.",
        ],
        "avoid": [
            "Do not wait overnight to see if it resolves.",
        ],
        "vet_when": "Emergency now.",
        "medication": "This requires urgent veterinary treatment, not home medication.",
    },
    {
        "key": "neurologic_or_systemic",
        "area": "behavior_neuro",
        "label": "Neurologic or major systemic concern",
        "symptoms": {"seizure": 5, "disoriented": 3, "head_tilt": 3, "weakness": 3, "extreme_lethargy": 3},
        "triggers": {"possible_toxin": 2},
        "summary": "Seizures, confusion, weakness, or a head tilt can indicate a neurologic or systemic problem.",
        "home_care": [
            "Keep the dog safe from falls and avoid stairs.",
            "Video the episode if it can be done safely for your veterinarian.",
        ],
        "avoid": [
            "Do not put hands near the mouth during a seizure.",
        ],
        "vet_when": "Urgent same-day or emergency care is recommended.",
        "medication": "Medication depends on the specific cause and should be determined by a veterinarian.",
    },
]

BREED_RULES = [
    {
        "name": "brachycephalic_airway",
        "match": {"French bulldog", "Boston bull", "pug", "Pekinese", "Shih-Tzu", "Japanese spaniel", "Brabancon griffon", "affenpinscher", "Lhasa"},
        "notes": [
            "Short-faced breeds can worsen quickly with heat, excitement, upper-airway noise, or breathing difficulty.",
            "Eye surface irritation and skin-fold inflammation can deserve earlier veterinary attention in these breeds.",
        ],
        "actions": {
            "breathing": [
                "Move to a cool, quiet place early and avoid exertion while preparing veterinary assessment.",
                "Treat noisy breathing, heavy panting out of proportion to exercise, or worsening heat intolerance as a higher-priority problem.",
            ],
            "ears_eyes": [
                "Eye redness, squinting, or discharge deserves prompt attention because shallow eye sockets can make eye injuries more serious.",
            ],
            "skin": [
                "Check facial folds, lip folds, and paw folds for trapped moisture or secondary infection.",
            ],
        },
        "vet_topics": [
            "brachycephalic airway syndrome risk",
            "skin-fold dermatitis",
            "corneal or eye-surface irritation",
        ],
    },
    {
        "name": "long_back_spine",
        "match": {"Dachshund", "basset", "Pembroke", "Cardigan", "Dandie Dinmont"},
        "notes": [
            "Long-backed breeds deserve extra caution with back pain, crying when picked up, weakness, or reluctance to jump.",
        ],
        "actions": {
            "injury": [
                "Use strict movement restriction if back pain or wobbliness appears.",
                "Avoid stairs, jumping, twisting, and rough play until a vet says otherwise.",
            ],
            "behavior_neuro": [
                "Rear-leg weakness or sudden dragging of the hind legs is more urgent in long-backed dogs.",
            ],
        },
        "vet_topics": [
            "intervertebral disc disease risk",
            "rear-limb neurologic changes",
        ],
    },
    {
        "name": "deep_chested_bloat",
        "match": {"Great Dane", "Weimaraner", "Doberman", "Irish setter", "Gordon setter", "standard poodle", "German shepherd", "Bouvier des Flandres", "Saint Bernard", "Irish wolfhound", "Bloodhound", "borzoi", "Scottish deerhound", "Afghan hound", "Rhodesian ridgeback"},
        "notes": [
            "Deep-chested breeds deserve extra caution with abdominal swelling, repeated retching, sudden restlessness, or collapse because bloat can be life-threatening.",
        ],
        "actions": {
            "stomach": [
                "Treat unproductive retching or a suddenly distended abdomen as an emergency in this breed group.",
                "Do not wait at home if the dog seems restless, painful, or increasingly distended.",
            ],
        },
        "vet_topics": [
            "gastric dilatation-volvulus risk",
            "emergency abdominal swelling",
        ],
    },
    {
        "name": "retriever_spaniel_ear_skin",
        "match": {"golden retriever", "Labrador retriever", "Chesapeake Bay retriever", "curly-coated retriever", "flat-coated retriever", "cocker spaniel", "Sussex spaniel", "Welsh springer spaniel", "English springer", "Blenheim spaniel", "Brittany spaniel", "Irish water spaniel", "clumber"},
        "notes": [
            "Recurring ear problems, itchy skin, or paw licking may deserve earlier work-up for allergy or chronic inflammation in this group.",
            "Swimming or damp ears can matter more in long-eared sporting breeds.",
        ],
        "actions": {
            "skin": [
                "Check paws, armpits, groin, and the underside of the ears for redness or yeast-like irritation.",
            ],
            "ears_eyes": [
                "Ask the vet whether chronic ear disease, allergy management, or repeated moisture exposure is contributing.",
            ],
        },
        "vet_topics": [
            "allergic skin disease",
            "recurrent ear inflammation",
            "secondary yeast or bacterial overgrowth",
        ],
    },
    {
        "name": "working_large_orthopedic",
        "match": {"German shepherd", "malinois", "Doberman", "Rottweiler", "boxer", "Bernese mountain dog", "Greater Swiss Mountain dog", "EntleBucher", "Appenzeller", "Bouvier des Flandres", "Old English sheepdog", "briard", "Newfoundland", "Leonberg", "Great Pyrenees", "kuvasz", "Tibetan mastiff", "bull mastiff", "Saint Bernard"},
        "notes": [
            "Large working breeds should be assessed promptly for activity-related lameness, swelling, or hind-end weakness.",
        ],
        "actions": {
            "injury": [
                "Reduce activity early and note whether the dog is stiff after rest, reluctant to rise, or worse after exercise.",
            ],
        },
        "vet_topics": [
            "joint and orthopedic strain",
            "hind-end weakness",
        ],
    },
    {
        "name": "northern_heat_coat",
        "match": {"Samoyed", "Siberian husky", "malamute", "Eskimo dog", "Norwegian elkhound", "keeshond", "chow", "Great Pyrenees", "kuvasz", "Newfoundland", "Leonberg"},
        "notes": [
            "Northern and heavy-coated breeds can overheat faster than expected in warm conditions or vigorous exercise.",
        ],
        "actions": {
            "breathing": [
                "Escalate heat, panting, or rapid breathing concerns sooner, especially after exercise or in warm environments.",
            ],
            "skin": [
                "Look under the dense coat for trapped moisture, hot spots, or hidden skin irritation.",
            ],
        },
        "vet_topics": [
            "heat stress risk",
            "coat-related skin irritation",
        ],
    },
    {
        "name": "toy_small_fast_decline",
        "match": {"Chihuahua", "Yorkshire terrier", "Pomeranian", "Maltese dog", "papillon", "toy terrier", "toy poodle", "miniature pinscher", "Italian greyhound", "Norwich terrier", "Norfolk terrier", "silky terrier", "Australian terrier"},
        "notes": [
            "Toy and very small breeds can dehydrate or become weak faster with vomiting, diarrhea, or poor appetite.",
        ],
        "actions": {
            "stomach": [
                "Watch hydration and energy very closely because small dogs can worsen faster when they are not eating or are losing fluid.",
            ],
            "injury": [
                "Even a mild limp after a jump can deserve earlier attention in very small breeds.",
            ],
        },
        "vet_topics": [
            "hydration and energy decline in small dogs",
            "fragility after falls or jumps",
        ],
    },
    {
        "name": "hounds_ear_eye_gi",
        "match": {"beagle", "basset", "bloodhound", "black-and-tan coonhound", "bluetick", "Walker hound", "redbone", "otterhound", "English foxhound", "Rhodesian ridgeback", "Saluki", "whippet", "Ibizan hound", "Scottish deerhound", "borzoi", "Afghan hound"},
        "notes": [
            "Floppy-eared hounds can be more prone to ear trouble, and tall deep-bodied hounds may also deserve caution with abdominal emergencies.",
        ],
        "actions": {
            "ears_eyes": [
                "Check the ear canal opening for odor, wax, or pain if the dog keeps shaking the head.",
            ],
            "stomach": [
                "In larger deep-bodied hounds, unproductive retching or abdominal distension should be taken seriously.",
            ],
        },
        "vet_topics": [
            "ear inflammation",
            "abdominal emergency risk in deeper-chested hounds",
        ],
    },
    {
        "name": "terrier_skin_paw",
        "match": {"Airedale", "American Staffordshire terrier", "Staffordshire bullterrier", "Bedlington terrier", "Border terrier", "Kerry blue terrier", "Irish terrier", "Lakeland terrier", "Scotch terrier", "Sealyham terrier", "West Highland white terrier", "wire-haired fox terrier", "soft-coated wheaten terrier", "cairn", "miniature schnauzer", "giant schnauzer", "standard schnauzer"},
        "notes": [
            "Terrier-type breeds often deserve closer attention for chronic skin irritation, paw licking, or recurring itchy flare-ups.",
        ],
        "actions": {
            "skin": [
                "Track whether itching is seasonal, foot-focused, or associated with recurrent red ears or hotspots.",
            ],
        },
        "vet_topics": [
            "chronic allergic skin disease",
            "paw-focused itch patterns",
        ],
    },
    {
        "name": "herding_neuro_mobility",
        "match": {"Border collie", "collie", "Shetland sheepdog", "kelpie", "groenendael", "malinois", "German shepherd", "Old English sheepdog", "briard", "Bouvier des Flandres"},
        "notes": [
            "Herding breeds with weakness, coordination changes, or hind-end pain deserve prompt neurologic and orthopedic evaluation.",
        ],
        "actions": {
            "injury": [
                "Note whether symptoms are triggered by work, agility, sharp turns, or repetitive activity.",
            ],
            "behavior_neuro": [
                "Head tilt, stumbling, or odd limb placement in these breeds is worth early veterinary discussion.",
            ],
        },
        "vet_topics": [
            "neurologic gait changes",
            "activity-related orthopedic pain",
        ],
    },
    {
        "name": "eye_surface_sensitive",
        "match": {"Shih-Tzu", "Pekinese", "Japanese spaniel", "Lhasa", "Maltese dog", "papillon", "French bulldog", "Boston bull", "pug"},
        "notes": [
            "Prominent-eye breeds deserve prompt attention for squinting, rubbing, or red eye because corneal injuries can worsen quickly.",
        ],
        "actions": {
            "ears_eyes": [
                "Do not delay eye checks if the dog is squinting, pawing at the eye, or keeping it closed.",
            ],
        },
        "vet_topics": [
            "corneal ulcer risk",
            "painful red eye",
        ],
    },
]


def get_questionnaire() -> dict:
    return QUESTIONNAIRE


def _option_label(option_group: str, key: str) -> str:
    if not key:
        return ""
    for option in QUESTIONNAIRE.get(option_group, []):
        if option["key"] == key:
            return option["label"]
    return key.replace("_", " ").title()


def _symptom_labels(area: str, symptoms: List[str] | Set[str]) -> List[str]:
    symptom_map = {
        item["key"]: item["label"]
        for item in QUESTIONNAIRE.get("symptoms", {}).get(area, [])
    }
    return [symptom_map.get(symptom, symptom.replace("_", " ").title()) for symptom in symptoms]


def _clean_breed_tokens(name: str) -> List[str]:
    if not name:
        return []
    tokens: List[str] = []

    if "(" in name and ")" in name:
        inner = name[name.find("(") + 1:name.rfind(")")]
        if "x" in inner:
            tokens.extend(part.strip() for part in inner.split("x"))

    cleaned = name.replace("(", "").replace(")", "").replace("Mix", "").strip()
    if "x" in cleaned:
        tokens.extend(part.strip() for part in cleaned.split("x"))
    elif cleaned:
        tokens.append(cleaned)

    normalized = []
    for token in tokens:
        token = " ".join(token.split())
        if token:
            normalized.append(token)
    return normalized


def _breed_watchouts(breed_name: str, lead_breed: str | None = None) -> List[str]:
    breed_tokens = set(_clean_breed_tokens(breed_name))
    if lead_breed:
        breed_tokens.update(_clean_breed_tokens(lead_breed))
    if not breed_tokens and breed_name:
        breed_tokens.add(breed_name)

    notes: List[str] = []
    for rule in BREED_RULES:
        if breed_tokens.intersection(rule["match"]):
            notes.extend(rule["notes"])
    return list(dict.fromkeys(notes))


def _matching_rules_for_breed(breed_name: str, lead_breed: str | None = None) -> List[dict]:
    breed_tokens = set(_clean_breed_tokens(breed_name))
    if lead_breed:
        breed_tokens.update(_clean_breed_tokens(lead_breed))
    if not breed_tokens and breed_name:
        breed_tokens.add(breed_name)

    matches = []
    for rule in BREED_RULES:
        if breed_tokens.intersection(rule["match"]):
            matches.append(rule)
    return matches


def _breed_specific_actions(breed_name: str, lead_breed: str | None, area: str) -> List[str]:
    breed_tokens = set(_clean_breed_tokens(breed_name))
    if lead_breed:
        breed_tokens.update(_clean_breed_tokens(lead_breed))
    if not breed_tokens and breed_name:
        breed_tokens.add(breed_name)

    actions: List[str] = []
    for rule in BREED_RULES:
        if breed_tokens.intersection(rule["match"]):
            actions.extend(rule.get("actions", {}).get(area, []))
    return list(dict.fromkeys(actions))


def _breed_vet_topics(breed_name: str, lead_breed: str | None) -> List[str]:
    topics: List[str] = []
    for rule in _matching_rules_for_breed(breed_name, lead_breed):
        topics.extend(rule.get("vet_topics", []))
    return list(dict.fromkeys(topics))


def _breed_action_matrix(breed_name: str, lead_breed: str | None = None) -> Dict[str, List[str]]:
    matrix = {area["key"]: [] for area in QUESTIONNAIRE["areas"]}
    for rule in _matching_rules_for_breed(breed_name, lead_breed):
        for area_key, actions in rule.get("actions", {}).items():
            matrix.setdefault(area_key, [])
            matrix[area_key].extend(actions)

    cleaned = {}
    for area_key, actions in matrix.items():
        if actions:
            cleaned[area_key] = list(dict.fromkeys(actions))
    return cleaned


def get_breed_profile(breed_name: str, lead_breed: str | None = None) -> Dict:
    watchouts = _breed_watchouts(breed_name, lead_breed)
    action_matrix = _breed_action_matrix(breed_name, lead_breed)
    topics = _breed_vet_topics(breed_name, lead_breed)
    parent_breeds = _clean_breed_tokens(breed_name) or ([lead_breed] if lead_breed else [])

    return {
        "breed": breed_name,
        "lead_breed": lead_breed,
        "is_mix": len(parent_breeds) > 1,
        "parents": parent_breeds,
        "watchouts": watchouts or ["General canine monitoring still matters most: appetite, energy, breathing, urination, stool, itching, and mobility changes should be tracked clearly."],
        "action_matrix": action_matrix,
        "vet_topics": topics or ["general health history", "symptom timeline", "changes in appetite, energy, stool, urine, skin, mobility, and breathing"],
        "risk_tags": [rule["name"] for rule in _matching_rules_for_breed(breed_name, lead_breed)] or ["general_canine_monitoring"],
    }


def build_breed_profile_catalog(breeds: List[str]) -> Dict[str, Dict]:
    return {breed: get_breed_profile(breed) for breed in breeds}


def _history_context(payload: Dict) -> List[str]:
    notes = []
    age_group = payload.get("age_group")
    sex = payload.get("sex")
    neuter_status = payload.get("neuter_status")
    diet = payload.get("diet")
    environment = payload.get("environment")
    duration = payload.get("duration")

    if age_group == "puppy":
        notes.append("Puppies can decline faster with vomiting, diarrhea, dehydration, or weakness.")
    elif age_group == "senior":
        notes.append("Senior dogs may have lower reserve and may need earlier assessment for pain, weakness, breathing changes, or appetite loss.")

    if sex in {"male", "female"} and neuter_status in {"neutered", "intact"}:
        notes.append(f"History context: {sex} and {neuter_status}. Hormonal status can matter for some urinary, skin, and behavior patterns.")

    if diet == "recent_change":
        notes.append("A recent diet change can matter more for stomach, stool, and itchy-skin flare-ups.")
    elif diet == "scavenger":
        notes.append("Dogs that scavenge or eat random items deserve more caution for GI upset, obstruction, and toxin exposure.")
    elif diet == "sensitive":
        notes.append("Known diet sensitivity can make mild stomach or skin flare-ups more plausible, but persistent signs still need veterinary interpretation.")

    if environment == "park_hike":
        notes.append("Outdoor exposure raises the relevance of insect bites, foxtails, muddy ears, parasites, and paw irritation.")
    elif environment == "multi_pet":
        notes.append("Multi-pet or daycare exposure can matter for coughing, skin irritation, and recurrent ear issues.")

    if duration == "recurrent":
        notes.append("Recurrent symptoms deserve a more systematic work-up rather than repeated spot treatment.")

    return notes


def create_handoff_summary(payload: Dict) -> str:
    triage = payload.get("triage") or {}
    prediction = payload.get("prediction") or {}
    breed = triage.get("breed") or prediction.get("top_breed") or "Unknown breed"
    lead_breed = triage.get("lead_breed") or prediction.get("lead_breed") or ""
    top_matches = triage.get("top_matches") or []

    lines = [
        "DogLens Vet Handoff Summary",
        "===========================",
        f"Identified breed result: {breed}",
    ]
    if lead_breed and lead_breed != breed:
        lines.append(f"Lead parent / primary breed signal: {lead_breed}")
    if prediction.get("confidence") is not None:
        lines.append(f"Prediction confidence: {prediction['confidence']}%")
    if prediction.get("is_mixed"):
        lines.append("Mix profile detected: Yes")
        mix_candidates = prediction.get("mix_candidates") or []
        if mix_candidates:
            lines.append(f"Top mix candidate: {mix_candidates[0]['label']} ({mix_candidates[0]['confidence']}%)")

    lines.extend([
        "",
        f"Triage level: {triage.get('triage_level', 'unknown')}",
        triage.get("triage_message", ""),
        "",
    ])

    symptom_area = triage.get("area_label") or triage.get("area")
    submitted_symptoms = triage.get("symptoms_selected_labels") or triage.get("symptoms_selected") or []
    if symptom_area or submitted_symptoms:
        lines.append("Case intake:")
        if symptom_area:
            lines.append(f"- Symptom area: {symptom_area}")
        if submitted_symptoms:
            lines.append(f"- Symptoms selected: {', '.join(submitted_symptoms)}")
        if triage.get("severity_label"):
            lines.append(f"- Severity: {triage['severity_label']}")
        if triage.get("duration_label"):
            lines.append(f"- Duration: {triage['duration_label']}")
        if triage.get("trigger_label"):
            lines.append(f"- Trigger context: {triage['trigger_label']}")
        if triage.get("age_group_label"):
            lines.append(f"- Age group: {triage['age_group_label']}")
        if triage.get("sex_label"):
            lines.append(f"- Sex: {triage['sex_label']}")
        if triage.get("neuter_status_label"):
            lines.append(f"- Neuter status: {triage['neuter_status_label']}")
        if triage.get("diet_label"):
            lines.append(f"- Diet context: {triage['diet_label']}")
        if triage.get("environment_label"):
            lines.append(f"- Environment context: {triage['environment_label']}")
        lines.append("")

    if triage.get("emergency_signs_present"):
        lines.append("Emergency signs selected:")
        lines.extend(f"- {sign}" for sign in triage["emergency_signs_present"])
        lines.append("")

    if triage.get("breed_watchouts"):
        lines.append("Breed-specific watchouts:")
        lines.extend(f"- {note}" for note in triage["breed_watchouts"])
        lines.append("")

    if triage.get("breed_actions"):
        lines.append("Breed-specific action notes:")
        lines.extend(f"- {note}" for note in triage["breed_actions"])
        lines.append("")

    if triage.get("history_context"):
        lines.append("History context notes:")
        lines.extend(f"- {note}" for note in triage["history_context"])
        lines.append("")

    if top_matches:
        lines.append("Top triage matches:")
        for match in top_matches:
            lines.append(f"- {match['label']}: {match['summary']}")
            lines.append(f"  Vet timing: {match['vet_when']}")
        lines.append("")

    if triage.get("vet_discussion_topics"):
        lines.append("Suggested vet discussion topics:")
        lines.extend(f"- {topic}" for topic in triage["vet_discussion_topics"])
        lines.append("")

    lines.append("DogLens note: This summary is a symptom triage aid and not a diagnosis or prescription.")
    return "\n".join(line for line in lines if line is not None)


def _triage_level_from_signals(symptoms: Set[str], severity: str, top_issue_key: str, trigger: str) -> str:
    if symptoms.intersection(EMERGENCY_SIGNS) or trigger == "possible_toxin" or top_issue_key in {"bloat_or_obstruction", "airway_or_heat_stress", "urinary_blockage"}:
        return "emergency"
    if severity == "severe" or top_issue_key in {"fracture_or_spinal_issue", "eye_injury_or_irritation", "neurologic_or_systemic"}:
        return "urgent"
    if severity == "moderate":
        return "soon"
    return "monitor"


def _level_message(level: str) -> str:
    return {
        "emergency": "Emergency: seek immediate veterinary care or an emergency clinic now.",
        "urgent": "Urgent: same-day veterinary assessment is recommended.",
        "soon": "Needs veterinary advice soon: book a prompt appointment and escalate sooner if worsening.",
        "monitor": "Monitor closely: mild signs may be watchable briefly, but contact your vet if they persist, worsen, or new red flags appear.",
    }[level]


def assess_health_case(payload: Dict) -> Dict:
    area = payload.get("area", "")
    severity = payload.get("severity", "mild")
    duration = payload.get("duration", "today")
    trigger = payload.get("trigger", "none")
    breed = payload.get("breed", "")
    lead_breed = payload.get("lead_breed")
    age_group = payload.get("age_group", "adult")
    sex = payload.get("sex", "unknown")
    neuter_status = payload.get("neuter_status", "unknown")
    diet = payload.get("diet", "regular")
    environment = payload.get("environment", "indoor")
    symptoms = set(payload.get("symptoms", []))

    matches = []
    for profile in CONDITION_PROFILES:
        if profile["area"] != area:
            continue

        score = 0
        for symptom, weight in profile["symptoms"].items():
            if symptom in symptoms:
                score += weight

        score += profile["triggers"].get(trigger, 0)
        if severity == "severe":
            score += 1
        if duration in {"days_4_plus", "recurrent"}:
            score += 1
        if age_group in {"puppy", "senior"}:
            score += 0.5

        if score > 0:
            matches.append((score, profile))

    matches.sort(key=lambda item: item[0], reverse=True)
    top_profiles = [profile for _, profile in matches[:3]]

    if not top_profiles:
        top_profiles = [
            {
                "key": "general_monitoring",
                "label": "General symptom monitoring",
                "summary": "The selected signs do not clearly fit one pattern. A veterinarian should interpret them in context.",
                "home_care": [
                    "Monitor energy, appetite, water intake, urination, bowel movements, and breathing.",
                    "Video or photograph the symptom if it happens intermittently.",
                ],
                "avoid": [
                    "Avoid starting medications without veterinary advice.",
                ],
                "vet_when": "If symptoms persist, worsen, or feel out of character for your dog, contact a veterinarian.",
                "medication": "Medication should only be started after veterinary review.",
            }
        ]

    top_issue = top_profiles[0]
    level = _triage_level_from_signals(symptoms, severity, top_issue["key"], trigger)
    emergency_signs_present = sorted(symptoms.intersection(EMERGENCY_SIGNS))
    breed_actions = _breed_specific_actions(breed, lead_breed, area)
    breed_topics = _breed_vet_topics(breed, lead_breed)
    history_context = _history_context(payload)

    return {
        "breed": breed,
        "lead_breed": lead_breed,
        "area": area,
        "area_label": _option_label("areas", area),
        "severity": severity,
        "severity_label": _option_label("severity", severity),
        "duration": duration,
        "duration_label": _option_label("duration", duration),
        "trigger": trigger,
        "trigger_label": _option_label("triggers", trigger),
        "age_group": age_group,
        "age_group_label": _option_label("age_groups", age_group),
        "sex": sex,
        "sex_label": _option_label("sex", sex),
        "neuter_status": neuter_status,
        "neuter_status_label": _option_label("neuter_status", neuter_status),
        "diet": diet,
        "diet_label": _option_label("diet", diet),
        "environment": environment,
        "environment_label": _option_label("environment", environment),
        "symptoms_selected": sorted(symptoms),
        "symptoms_selected_labels": _symptom_labels(area, sorted(symptoms)),
        "triage_level": level,
        "triage_message": _level_message(level),
        "not_diagnosis": "This is a symptom triage aid, not a diagnosis. Veterinary examination is still the standard for treatment decisions.",
        "top_matches": [
            {
                "label": profile["label"],
                "summary": profile["summary"],
                "home_care": profile["home_care"],
                "avoid": profile["avoid"],
                "vet_when": profile["vet_when"],
                "medication": profile["medication"],
            }
            for profile in top_profiles
        ],
        "breed_watchouts": _breed_watchouts(breed, lead_breed),
        "breed_actions": breed_actions,
        "vet_discussion_topics": breed_topics,
        "history_context": history_context,
        "emergency_signs_present": emergency_signs_present,
        "poison_help": "(888) 426-4435",
    }
