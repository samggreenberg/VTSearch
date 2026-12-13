"""Demo dataset category lists for image media.

These are the hardcoded category label sets used by the image demo
datasets exposed in :class:`vtscore.media.image.media_type.ImageMediaType`.
They are pure data - kept here to keep ``media_type.py`` focused on the
``MediaType`` contract.
"""

from __future__ import annotations


# Raw Places365 category list, copied verbatim from
# https://github.com/CSAILVision/places365/blob/master/categories_places365.txt
# Each line is "<path> <index>" where <path> is "/<letter>/<name>" with an
# optional subcategory.  The list is ordered by index 0..364 so a simple
# splitlines() yields the categories in label-index order.
_PLACES365_CATEGORIES_RAW = """\
/a/airfield 0
/a/airplane_cabin 1
/a/airport_terminal 2
/a/alcove 3
/a/alley 4
/a/amphitheater 5
/a/amusement_arcade 6
/a/amusement_park 7
/a/apartment_building/outdoor 8
/a/aquarium 9
/a/aqueduct 10
/a/arcade 11
/a/arch 12
/a/archaelogical_excavation 13
/a/archive 14
/a/arena/hockey 15
/a/arena/performance 16
/a/arena/rodeo 17
/a/army_base 18
/a/art_gallery 19
/a/art_school 20
/a/art_studio 21
/a/artists_loft 22
/a/assembly_line 23
/a/athletic_field/outdoor 24
/a/atrium/public 25
/a/attic 26
/a/auditorium 27
/a/auto_factory 28
/a/auto_showroom 29
/b/badlands 30
/b/bakery/shop 31
/b/balcony/exterior 32
/b/balcony/interior 33
/b/ball_pit 34
/b/ballroom 35
/b/bamboo_forest 36
/b/bank_vault 37
/b/banquet_hall 38
/b/bar 39
/b/barn 40
/b/barndoor 41
/b/baseball_field 42
/b/basement 43
/b/basketball_court/indoor 44
/b/bathroom 45
/b/bazaar/indoor 46
/b/bazaar/outdoor 47
/b/beach 48
/b/beach_house 49
/b/beauty_salon 50
/b/bedchamber 51
/b/bedroom 52
/b/beer_garden 53
/b/beer_hall 54
/b/berth 55
/b/biology_laboratory 56
/b/boardwalk 57
/b/boat_deck 58
/b/boathouse 59
/b/bookstore 60
/b/booth/indoor 61
/b/botanical_garden 62
/b/bow_window/indoor 63
/b/bowling_alley 64
/b/boxing_ring 65
/b/bridge 66
/b/building_facade 67
/b/bullring 68
/b/burial_chamber 69
/b/bus_interior 70
/b/bus_station/indoor 71
/b/butchers_shop 72
/b/butte 73
/c/cabin/outdoor 74
/c/cafeteria 75
/c/campsite 76
/c/campus 77
/c/canal/natural 78
/c/canal/urban 79
/c/candy_store 80
/c/canyon 81
/c/car_interior 82
/c/carrousel 83
/c/castle 84
/c/catacomb 85
/c/cemetery 86
/c/chalet 87
/c/chemistry_lab 88
/c/childs_room 89
/c/church/indoor 90
/c/church/outdoor 91
/c/classroom 92
/c/clean_room 93
/c/cliff 94
/c/closet 95
/c/clothing_store 96
/c/coast 97
/c/cockpit 98
/c/coffee_shop 99
/c/computer_room 100
/c/conference_center 101
/c/conference_room 102
/c/construction_site 103
/c/corn_field 104
/c/corral 105
/c/corridor 106
/c/cottage 107
/c/courthouse 108
/c/courtyard 109
/c/creek 110
/c/crevasse 111
/c/crosswalk 112
/d/dam 113
/d/delicatessen 114
/d/department_store 115
/d/desert/sand 116
/d/desert/vegetation 117
/d/desert_road 118
/d/diner/outdoor 119
/d/dining_hall 120
/d/dining_room 121
/d/discotheque 122
/d/doorway/outdoor 123
/d/dorm_room 124
/d/downtown 125
/d/dressing_room 126
/d/driveway 127
/d/drugstore 128
/e/elevator/door 129
/e/elevator_lobby 130
/e/elevator_shaft 131
/e/embassy 132
/e/engine_room 133
/e/entrance_hall 134
/e/escalator/indoor 135
/e/excavation 136
/f/fabric_store 137
/f/farm 138
/f/fastfood_restaurant 139
/f/field/cultivated 140
/f/field/wild 141
/f/field_road 142
/f/fire_escape 143
/f/fire_station 144
/f/fishpond 145
/f/flea_market/indoor 146
/f/florist_shop/indoor 147
/f/food_court 148
/f/football_field 149
/f/forest/broadleaf 150
/f/forest_path 151
/f/forest_road 152
/f/formal_garden 153
/f/fountain 154
/g/galley 155
/g/garage/indoor 156
/g/garage/outdoor 157
/g/gas_station 158
/g/gazebo/exterior 159
/g/general_store/indoor 160
/g/general_store/outdoor 161
/g/gift_shop 162
/g/glacier 163
/g/golf_course 164
/g/greenhouse/indoor 165
/g/greenhouse/outdoor 166
/g/grotto 167
/g/gymnasium/indoor 168
/h/hangar/indoor 169
/h/hangar/outdoor 170
/h/harbor 171
/h/hardware_store 172
/h/hayfield 173
/h/heliport 174
/h/highway 175
/h/home_office 176
/h/home_theater 177
/h/hospital 178
/h/hospital_room 179
/h/hot_spring 180
/h/hotel/outdoor 181
/h/hotel_room 182
/h/house 183
/h/hunting_lodge/outdoor 184
/i/ice_cream_parlor 185
/i/ice_floe 186
/i/ice_shelf 187
/i/ice_skating_rink/indoor 188
/i/ice_skating_rink/outdoor 189
/i/iceberg 190
/i/igloo 191
/i/industrial_area 192
/i/inn/outdoor 193
/i/islet 194
/j/jacuzzi/indoor 195
/j/jail_cell 196
/j/japanese_garden 197
/j/jewelry_shop 198
/j/junkyard 199
/k/kasbah 200
/k/kennel/outdoor 201
/k/kindergarden_classroom 202
/k/kitchen 203
/l/lagoon 204
/l/lake/natural 205
/l/landfill 206
/l/landing_deck 207
/l/laundromat 208
/l/lawn 209
/l/lecture_room 210
/l/legislative_chamber 211
/l/library/indoor 212
/l/library/outdoor 213
/l/lighthouse 214
/l/living_room 215
/l/loading_dock 216
/l/lobby 217
/l/lock_chamber 218
/l/locker_room 219
/m/mansion 220
/m/manufactured_home 221
/m/market/indoor 222
/m/market/outdoor 223
/m/marsh 224
/m/martial_arts_gym 225
/m/mausoleum 226
/m/medina 227
/m/mezzanine 228
/m/moat/water 229
/m/mosque/outdoor 230
/m/motel 231
/m/mountain 232
/m/mountain_path 233
/m/mountain_snowy 234
/m/movie_theater/indoor 235
/m/museum/indoor 236
/m/museum/outdoor 237
/m/music_studio 238
/n/natural_history_museum 239
/n/nursery 240
/n/nursing_home 241
/o/oast_house 242
/o/ocean 243
/o/office 244
/o/office_building 245
/o/office_cubicles 246
/o/oilrig 247
/o/operating_room 248
/o/orchard 249
/o/orchestra_pit 250
/p/pagoda 251
/p/palace 252
/p/pantry 253
/p/park 254
/p/parking_garage/indoor 255
/p/parking_garage/outdoor 256
/p/parking_lot 257
/p/pasture 258
/p/patio 259
/p/pavilion 260
/p/pet_shop 261
/p/pharmacy 262
/p/phone_booth 263
/p/physics_laboratory 264
/p/picnic_area 265
/p/pier 266
/p/pizzeria 267
/p/playground 268
/p/playroom 269
/p/plaza 270
/p/pond 271
/p/porch 272
/p/promenade 273
/p/pub/indoor 274
/r/racecourse 275
/r/raceway 276
/r/raft 277
/r/railroad_track 278
/r/rainforest 279
/r/reception 280
/r/recreation_room 281
/r/repair_shop 282
/r/residential_neighborhood 283
/r/restaurant 284
/r/restaurant_kitchen 285
/r/restaurant_patio 286
/r/rice_paddy 287
/r/river 288
/r/rock_arch 289
/r/roof_garden 290
/r/rope_bridge 291
/r/ruin 292
/r/runway 293
/s/sandbox 294
/s/sauna 295
/s/schoolhouse 296
/s/science_museum 297
/s/server_room 298
/s/shed 299
/s/shoe_shop 300
/s/shopfront 301
/s/shopping_mall/indoor 302
/s/shower 303
/s/ski_resort 304
/s/ski_slope 305
/s/sky 306
/s/skyscraper 307
/s/slum 308
/s/snowfield 309
/s/soccer_field 310
/s/stable 311
/s/stadium/baseball 312
/s/stadium/football 313
/s/stadium/soccer 314
/s/stage/indoor 315
/s/stage/outdoor 316
/s/staircase 317
/s/storage_room 318
/s/street 319
/s/subway_station/platform 320
/s/supermarket 321
/s/sushi_bar 322
/s/swamp 323
/s/swimming_hole 324
/s/swimming_pool/indoor 325
/s/swimming_pool/outdoor 326
/s/synagogue/outdoor 327
/t/television_room 328
/t/television_studio 329
/t/temple/asia 330
/t/throne_room 331
/t/ticket_booth 332
/t/topiary_garden 333
/t/tower 334
/t/toyshop 335
/t/train_interior 336
/t/train_station/platform 337
/t/tree_farm 338
/t/tree_house 339
/t/trench 340
/t/tundra 341
/u/underwater/ocean_deep 342
/u/utility_room 343
/v/valley 344
/v/vegetable_garden 345
/v/veterinarians_office 346
/v/viaduct 347
/v/village 348
/v/vineyard 349
/v/volcano 350
/v/volleyball_court/outdoor 351
/w/waiting_room 352
/w/water_park 353
/w/water_tower 354
/w/waterfall 355
/w/watering_hole 356
/w/wave 357
/w/wet_bar 358
/w/wheat_field 359
/w/wind_farm 360
/w/windmill 361
/y/yard 362
/y/youth_hostel 363
/z/zen_garden 364
"""


def _parse_places365_categories(raw: str) -> list[str]:
    """Convert raw Places365 category lines into a flat name list.

    Each input line is ``"<path> <index>"`` (e.g. ``"/b/bakery/shop 31"``).
    The leading ``/<letter>/`` prefix is stripped and remaining ``/`` are
    replaced with ``_`` so the result is a flat, filesystem-friendly name
    (``bakery_shop``).  Lines are kept in their original order so the list
    is indexable by the integer label from ``places365_val.txt``.
    """
    out: list[str] = []
    for line in raw.strip().splitlines():
        path = line.rsplit(" ", 1)[0]
        cleaned = path.split("/", 2)[2].replace("/", "_")
        out.append(cleaned)
    return out


PLACES365_CATEGORIES = _parse_places365_categories(_PLACES365_CATEGORIES_RAW)


DEMO_CATEGORIES_CALTECH101 = [
    "airplanes",
    "bonsai",
    "car_side",
    "chandelier",
    "cougar_face",
    "crab",
    "dalmatian",
    "dolphin",
    "elephant",
    "ferry",
    "flamingo",
    "grand_piano",
    "hawksbill",
    "helicopter",
    "ibis",
    "kangaroo",
    "ketch",
    "lamp",
    "laptop",
    "nautilus",
    "starfish",
    "stop_sign",
    "sunflower",
    "trilobite",
    "watch",
]

DEMO_CATEGORIES_CALTECH256 = [
    "003.backpack",
    "024.butterfly",
    "028.camel",
    "029.cannon",
    "038.chimp",
    "046.computer-monitor",
    "069.fighter-jet",
    "084.giraffe",
    "085.goat",
    "086.golden-gate-bridge",
    "096.hammock",
    "107.hot-air-balloon",
    "122.kayak",
    "129.leopards-101",
    "132.light-house",
    "145.motorbikes-101",
    "147.mushroom",
    "151.ostrich",
    "158.penguin",
    "167.pyramid",
    "178.school-bus",
    "200.stained-glass",
    "207.swan",
    "245.windmill",
    "246.wine-bottle",
]

OXFORD_FLOWERS_CATEGORIES = [
    "pink primrose",
    "hard-leaved pocket orchid",
    "canterbury bells",
    "sweet pea",
    "english marigold",
    "tiger lily",
    "moon orchid",
    "bird of paradise",
    "monkshood",
    "globe thistle",
    "snapdragon",
    "colt's foot",
    "king protea",
    "spear thistle",
    "yellow iris",
    "globe-flower",
    "purple coneflower",
    "peruvian lily",
    "balloon flower",
    "giant white arum lily",
    "fire lily",
    "pincushion flower",
    "fritillary",
    "red ginger",
    "grape hyacinth",
    "corn poppy",
    "prince of wales feathers",
    "stemless gentian",
    "artichoke",
    "sweet william",
    "carnation",
    "garden phlox",
    "love in the mist",
    "mexican aster",
    "alpine sea holly",
    "ruby-lipped cattleya",
    "cape flower",
    "great masterwort",
    "siam tulip",
    "lenten rose",
    "barbeton daisy",
    "daffodil",
    "sword lily",
    "poinsettia",
    "bolero deep blue",
    "wallflower",
    "marigold",
    "buttercup",
    "oxeye daisy",
    "common dandelion",
    "petunia",
    "wild pansy",
    "primula",
    "sunflower",
    "pelargonium",
    "bishop of llandaff",
    "gaura",
    "geranium",
    "orange dahlia",
    "pink-yellow dahlia",
    "cautleya spicata",
    "japanese anemone",
    "black-eyed susan",
    "silverbush",
    "californian poppy",
    "osteospermum",
    "spring crocus",
    "bearded iris",
    "windflower",
    "tree poppy",
    "gazania",
    "azalea",
    "water lily",
    "rose",
    "thorn apple",
    "morning glory",
    "passion flower",
    "lotus",
    "toad lily",
    "anthurium",
    "frangipani",
    "clematis",
    "hibiscus",
    "columbine",
    "desert-rose",
    "tree mallow",
    "magnolia",
    "cyclamen",
    "watercress",
    "canna lily",
    "hippeastrum",
    "bee balm",
    "ball moss",
    "foxglove",
    "bougainvillea",
    "camellia",
    "mallow",
    "mexican petunia",
    "bromelia",
    "blanket flower",
    "trumpet creeper",
    "blackberry lily",
]

FOOD101_CATEGORIES = [
    "apple_pie",
    "baby_back_ribs",
    "baklava",
    "beef_carpaccio",
    "beef_tartare",
    "beet_salad",
    "beignets",
    "bibimbap",
    "bread_pudding",
    "breakfast_burrito",
    "bruschetta",
    "caesar_salad",
    "cannoli",
    "caprese_salad",
    "carrot_cake",
    "ceviche",
    "cheesecake",
    "cheese_plate",
    "chicken_curry",
    "chicken_quesadilla",
    "chicken_wings",
    "chocolate_cake",
    "chocolate_mousse",
    "churros",
    "clam_chowder",
    "club_sandwich",
    "crab_cakes",
    "creme_brulee",
    "croque_madame",
    "cup_cakes",
    "deviled_eggs",
    "donuts",
    "dumplings",
    "edamame",
    "eggs_benedict",
    "escargots",
    "falafel",
    "filet_mignon",
    "fish_and_chips",
    "foie_gras",
    "french_fries",
    "french_onion_soup",
    "french_toast",
    "fried_calamari",
    "fried_rice",
    "frozen_yogurt",
    "garlic_bread",
    "gnocchi",
    "greek_salad",
    "grilled_cheese_sandwich",
    "grilled_salmon",
    "guacamole",
    "gyoza",
    "hamburger",
    "hot_and_sour_soup",
    "hot_dog",
    "huevos_rancheros",
    "hummus",
    "ice_cream",
    "lasagna",
    "lobster_bisque",
    "lobster_roll_sandwich",
    "macaroni_and_cheese",
    "macarons",
    "miso_soup",
    "mussels",
    "nachos",
    "omelette",
    "onion_rings",
    "oysters",
    "pad_thai",
    "paella",
    "pancakes",
    "panna_cotta",
    "peking_duck",
    "pho",
    "pizza",
    "pork_chop",
    "poutine",
    "prime_rib",
    "pulled_pork_sandwich",
    "ramen",
    "ravioli",
    "red_velvet_cake",
    "risotto",
    "samosa",
    "sashimi",
    "scallops",
    "seaweed_salad",
    "shrimp_and_grits",
    "spaghetti_bolognese",
    "spaghetti_carbonara",
    "spring_rolls",
    "steak",
    "strawberry_shortcake",
    "sushi",
    "tacos",
    "takoyaki",
    "tiramisu",
    "tuna_tartare",
    "waffles",
]

EUROSAT_CATEGORIES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

# Revisited Oxford Buildings (ROxford5k) landmark categories.  Each is a
# filename prefix in the Oxford Buildings image set (e.g. ``all_souls_000013``);
# the 11 named landmarks are the dataset's query buildings.  ``other`` collects
# the remaining Oxford photos, which act as distractors in the haystack so the
# structural search has a realistic non-match background to reject.
ROXFORD_CATEGORIES = [
    "all_souls",
    "ashmolean",
    "balliol",
    "bodleian",
    "christ_church",
    "cornmarket",
    "hertford",
    "keble",
    "magdalen",
    "pitt_rivers",
    "radcliffe_camera",
    "other",
]

# OpenLogo brand categories: the 32 FlickrLogos-32 brands, which form OpenLogo's
# "supervised" core (the classes with labeled training data).  These are display
# names; OpenLogo stores class labels in a normalized lowercase-alphanumeric form
# ("coca-cola" -> "cocacola", "Stella Artois" -> "stellaartois"), so the loader
# matches both sides through a punctuation/case-insensitive key rather than by
# exact string.  For any one brand the other 31 supply the distractor haystack the
# structural (instance-matching) search must reject — the same setup ROxford's
# "other" bucket provides for landmarks.
OPENLOGO_CATEGORIES = [
    "Adidas",
    "Aldi",
    "Apple",
    "Becks",
    "BMW",
    "Carlsberg",
    "Chimay",
    "Coca-Cola",
    "Corona",
    "DHL",
    "Erdinger",
    "Esso",
    "Fedex",
    "Ferrari",
    "Ford",
    "Foster's",
    "Google",
    "Guinness",
    "Heineken",
    "HP",
    "Milka",
    "Nvidia",
    "Paulaner",
    "Pepsi",
    "Ritter Sport",
    "Shell",
    "Singha",
    "Starbucks",
    "Stella Artois",
    "Texaco",
    "Tsingtao",
    "UPS",
]


# Visual Genome object categories.  The 100 most frequent object names in
# Visual Genome's ``objects.json`` (the well-known VG scene-graph object
# vocabulary), used as the multi-label ground-truth space for the VG demo
# dataset.  Unlike every other image demo, these are NOT mutually exclusive: a
# single VG image is typically a positive example of several of these at once
# (e.g. a street photo is in ``car``, ``person``, ``building``, ``sign`` …).
VISUAL_GENOME_CATEGORIES = [
    "man",
    "person",
    "woman",
    "window",
    "tree",
    "building",
    "shirt",
    "wall",
    "sign",
    "head",
    "hand",
    "leg",
    "table",
    "hair",
    "car",
    "pole",
    "light",
    "leaf",
    "grass",
    "people",
    "ear",
    "pants",
    "eye",
    "water",
    "shoe",
    "fence",
    "door",
    "nose",
    "wheel",
    "chair",
    "boy",
    "letter",
    "plate",
    "jacket",
    "shadow",
    "tail",
    "line",
    "face",
    "clouds",
    "umbrella",
    "flower",
    "boat",
    "tile",
    "road",
    "sky",
    "snow",
    "arm",
    "bag",
    "rock",
    "horse",
    "branch",
    "roof",
    "tire",
    "sidewalk",
    "girl",
    "cloud",
    "bottle",
    "bird",
    "bench",
    "bus",
    "track",
    "field",
    "dog",
    "hat",
    "mountain",
    "bowl",
    "cup",
    "bush",
    "neck",
    "elephant",
    "trunk",
    "sink",
    "foot",
    "cap",
    "glass",
    "box",
    "street",
    "train",
    "floor",
    "skis",
    "book",
    "bed",
    "giraffe",
    "kite",
    "zebra",
    "pizza",
    "plane",
    "clock",
    "bike",
    "cow",
    "surfboard",
    "truck",
    "ball",
    "banana",
    "cat",
    "sheep",
    "skateboard",
    "laptop",
    "tower",
    "bear",
]


# Enrico (Enhanced Rico): 20 mobile-UI "design topics" — the screen-function
# taxonomy from Leiva et al., "Enrico: A Dataset for Topic Modeling of Mobile UI
# Designs" (MobileHCI 2020).  Each Rico Android screenshot is labeled with
# exactly one of these.  Stored here in display (Title-case) form; the raw
# ``design_topics.csv`` uses the lowercase single-token spelling (e.g.
# ``mediaplayer``), which ``_collect_enrico_files`` folds to these via a
# case-insensitive lookup.  ``Bare`` (near-empty screens) and ``Other``
# (catch-all) are kept for completeness but are deliberately not given eval
# queries — they describe no visual subject a user would search for.
# RVL-CDIP: 16 balanced document-image *types* (letter, form, email, invoice,
# resume, memo, …).  Scanned grayscale document images, not born-digital
# screenshots — the "document screenshot" corner of digitally-native imagery,
# and a clean 16-way label set for retrieval eval.  ORDER MATTERS: these are the
# ClassLabel ``names`` of the demo-sized parquet mirror we pull
# (``jordyvl/rvl_cdip_100_examples_per_class``), so the integer ``label``
# column indexes directly into this list.  This is the *canonical* RVL-CDIP
# ClassLabel ordering (letter=0 … memo=15), not alphabetical — the mirror
# inherits it from ``aharley/rvl_cdip``.  Do not reorder without re-checking
# the mirror's ClassLabel ordering (its dataset card's ``class_label.names``).
RVL_CDIP_CATEGORIES = [
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific report",
    "scientific publication",
    "specification",
    "file folder",
    "news article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
]


# RICO-Screen2Words: Android app-store *category* (app genre) of the app each
# mobile-UI screenshot came from — a Google Play taxonomy.  Unlike Enrico's
# screen-function labels, this asks "what kind of app is this?", a harder,
# semantic signal for a screenshot embedder.  A curated subset of common,
# visually-distinguishable Play categories; ``download_rico_screen2words`` folds
# the raw parquet ``category`` strings to these via case/punctuation-insensitive
# matching, so minor spelling drift in the source data still lands here.
RICO_SCREEN2WORDS_CATEGORIES = [
    "Books & Reference",
    "Business",
    "Communication",
    "Finance",
    "Food & Drink",
    "Health & Fitness",
    "Maps & Navigation",
    "Music & Audio",
    "News & Magazines",
    "Photography",
    "Productivity",
    "Shopping",
    "Social",
    "Sports",
    "Travel & Local",
    "Weather",
]


# ------------------------------------------------------------------
# Rico UI semantics (the boxed-icon screenshot demo)
# ------------------------------------------------------------------
# Unlike ENRICO_CATEGORIES / RICO_SCREEN2WORDS_CATEGORIES, which label a *whole
# screen*, these name the individual icons drawn on it.  The source's
# ``content_or_function`` field carries ~98 distinct icon semantics as snake_case
# tokens; this is a curated subset of 32 that are frequent (each ≥1,000
# instances corpus-wide) and visually distinguishable from one another.
#
# Each entry is ``(source_token, display_name)``.  We show the display name
# because the category string is what a user reads in the picker and what a text
# embedder is prompted with, and "Back arrow" is a far better query than
# "arrow_backward".  Deliberately included near-neighbours (the four arrows;
# Add vs. Close; Play vs. Pause) keep the demo honest — a detector that cannot
# tell an up arrow from a down arrow should not score well on it.
#
# Excluded despite being frequent: ``avatar`` (arbitrary user photos, not an icon
# shape), ``national_flag`` and ``weather`` (whole families under one token), and
# ``wallpaper`` / ``font`` (label the screen's content, not a glyph).
RICO_ICON_IDENTITIES: list[tuple[str, str]] = [
    ("arrow_backward", "Back arrow"),
    ("arrow_forward", "Forward arrow"),
    ("arrow_upward", "Up arrow"),
    ("arrow_downward", "Down arrow"),
    ("expand_more", "Expand chevron"),
    ("menu", "Hamburger menu"),
    ("more", "Overflow menu"),
    ("search", "Search"),
    ("close", "Close"),
    ("add", "Add"),
    ("minus", "Minus"),
    ("check", "Checkmark"),
    ("play", "Play"),
    ("pause", "Pause"),
    ("refresh", "Refresh"),
    ("share", "Share"),
    ("settings", "Settings gear"),
    ("chat", "Chat bubble"),
    ("favorite", "Heart"),
    ("star", "Star"),
    ("home", "Home"),
    ("edit", "Edit pencil"),
    ("cart", "Shopping cart"),
    ("notifications", "Notification bell"),
    ("email", "Envelope"),
    ("delete", "Trash"),
    ("location", "Location pin"),
    ("date_range", "Calendar"),
    ("file_download", "Download"),
    ("call", "Phone"),
    ("microphone", "Microphone"),
    ("info", "Info"),
]

RICO_ICON_CATEGORIES = [display for _token, display in RICO_ICON_IDENTITIES]


ENRICO_CATEGORIES = [
    "Bare",
    "Camera",
    "Chat",
    "Dialer",
    "Editor",
    "Form",
    "Gallery",
    "List",
    "Login",
    "Maps",
    "MediaPlayer",
    "Menu",
    "Modal",
    "News",
    "Other",
    "Profile",
    "Search",
    "Settings",
    "Terms",
    "Tutorial",
]


# ------------------------------------------------------------------
# VGGFace2 (Faces demo) - a curated identity subset
# ------------------------------------------------------------------
# The VGGFace2 test split ships 500 identities as ``test/n######/*.jpg``
# folders; the Faces demo uses a hand-picked, gender-balanced subset of 40
# well-populated identities (each has 469+ in-the-wild photos with wide pose,
# age and lighting variation).  Each entry is ``(class_id, display_name)``:
# the class id is the on-disk folder name, the display name is the ``category``
# label the demo stamps on every photo of that person (and the ground-truth
# identity the eval framework scores).  Names are taken from VGGFace2's own
# ``identity_meta.csv`` and restricted to plain ASCII so the label round-trips
# cleanly through the UI and eval queries.
VGGFACE2_IDENTITIES: list[tuple[str, str]] = [
    ("n000149", "Aishwarya Rai Bachchan"),
    ("n000363", "Alodia Gosiengfiao"),
    ("n000659", "Anne-Marie Duff"),
    ("n000667", "Annette Bening"),
    ("n001190", "Brendan Rodgers"),
    ("n001368", "Carlo Conti"),
    ("n001708", "Clare Grant"),
    ("n002389", "Edward Furlong"),
    ("n002664", "Evangelos Venizelos"),
    ("n002684", "Ewan McGregor"),
    ("n002878", "Frank de Boer"),
    ("n002880", "Frankie Muniz"),
    ("n003001", "Genelia DSouza"),
    ("n003205", "Gregg Popovich"),
    ("n003217", "Grzegorz Schetyna"),
    ("n003298", "Haley Joel Osment"),
    ("n003461", "Himesh Reshammiya"),
    ("n003554", "Ileana DCruz"),
    ("n004050", "Jessica Seinfeld"),
    ("n004563", "Kareena Kapoor Khan"),
    ("n004586", "Karl Urban"),
    ("n004652", "Katie Holmes"),
    ("n004738", "Kevin Dillon"),
    ("n004743", "Kevin Jonas"),
    ("n004813", "Kim Wilde"),
    ("n004826", "Kimora Lee Simmons"),
    ("n005159", "Liam Neeson"),
    ("n005179", "Lin Dan"),
    ("n005226", "Liza Minnelli"),
    ("n005490", "Manuel Neuer"),
    ("n005666", "Marissa Jaret Winokur"),
    ("n005723", "Martha Reeves"),
    ("n005758", "Marvin Humes"),
    ("n006772", "Park Bo-young"),
    ("n007368", "Ricky Schroder"),
    ("n008183", "Spencer Pratt"),
    ("n008710", "Trudie Styler"),
    ("n008937", "Vivica A. Fox"),
    ("n008989", "Wendi Deng Murdoch"),
    ("n009123", "Yulia Volkova"),
]

# Display-name category list, in the same order as ``VGGFACE2_IDENTITIES``.
VGGFACE2_CATEGORIES: list[str] = [name for _cid, name in VGGFACE2_IDENTITIES]


# ------------------------------------------------------------------
# Celebrity Together (Celebrities in Context demo) - a curated subset
# ------------------------------------------------------------------
# Celebrity Together (Zhong, Arandjelovic & Zisserman, ECCV 2018 workshops) is ~194k
# red-carpet / event / press photos, most holding two to four people, each
# celebrity face boxed and named.  Where VGGFace2's photos are framed on one
# face, these are whole scenes, so a face search has to localise the face
# first.  The demo takes 60 recognisable people with 150+ photos each on the
# HuggingFace mirror (30 women, 30 men; actors, musicians, TV hosts, Bollywood
# and sport).  Names are the dataset's own (VGG Face's 2,622-identity list).
# A photo's ``category`` is the person it was picked for; anyone else in it
# goes unlabelled.  The photos per person are pinned in
# ``vtscore/media/assets/celebrity_together.json``, which
# ``scripts/data/build_celebrity_together_manifest.py`` builds from this list.
CELEBRITY_TOGETHER_CATEGORIES: list[str] = [
    "Aamir Khan",
    "Adam Driver",
    "Akshay Kumar",
    "Amitabh Bachchan",
    "Amy Poehler",
    "Andrew Garfield",
    "Anne Hathaway",
    "Blake Lively",
    "Bradley Cooper",
    "Cara Delevingne",
    "Carrie Underwood",
    "Chris Hemsworth",
    "Colin Firth",
    "Daniel Craig",
    "Emma Stone",
    "Eva Longoria",
    "Harry Styles",
    "Helen Mirren",
    "Helena Bonham Carter",
    "Hugh Jackman",
    "Hugh Laurie",
    "Idris Elba",
    "James Corden",
    "Jamie Chung",
    "Jamie Foxx",
    "Jared Leto",
    "Jimmy Fallon",
    "Julia Roberts",
    "Katy Perry",
    "Kerry Washington",
    "Kevin Bacon",
    "Kevin Hart",
    "Kristen Stewart",
    "Maria Sharapova",
    "Marion Cotillard",
    "Megan Fox",
    "Melissa McCarthy",
    "Michael Fassbender",
    "Mila Kunis",
    "Miley Cyrus",
    "Mindy Kaling",
    "Natalie Portman",
    "Nicki Minaj",
    "Quentin Tarantino",
    "Rachel McAdams",
    "Rita Ora",
    "Robert Pattinson",
    "Ryan Reynolds",
    "Samuel L. Jackson",
    "Sandra Oh",
    "Seth Rogen",
    "Snoop Dogg",
    "Sonam Kapoor",
    "Steve Carell",
    "Steven Yeun",
    "Taraji P. Henson",
    "Taylor Swift",
    "Tom Hiddleston",
    "Zac Efron",
    "Zoe Saldana",
]
