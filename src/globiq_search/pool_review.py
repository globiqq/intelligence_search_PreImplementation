"""Resolution of the 239 lexical-pooling pairs flagged by the Wave-1 audit (generated once; reviewed by the assistant, PROVISIONAL).

Each pair (concept, product) is either a genuinely missing marginal neighbour (``ADDED_MARGINAL``, also written into
``query_bank.CONCEPTS``) or an EXPLICITLY IRRELEVANT product (``EXPLICIT_IRRELEVANT``): a grade-0 judgment row is written
for it, so it is *judged irrelevant*, not merely unjudged. Specific rationales were written for pairs with a real semantic
relationship (homonyms, explicit exclusions in the description, neighbouring concepts); the rest share only a generic word.
Owner review may overturn any of them (see evalset.apply_owner_corrections).
"""
from __future__ import annotations

JUDGE = "assistant_draft_v2"

# (concept, product_code) -> (grade, rationale)
ADDED_MARGINAL: dict[tuple[str, str], tuple[int, str]] = {('dried_fruit', '200899'): (1,
                             'Prepared or preserved fruit and nuts (with added sugar/spirit): a related preserved-fruit neighbour, not '
                             'dried fruit as such.'),
 ('ink', '960990'): (1, 'Pastels, drawing charcoals and writing/drawing chalks: related writing/drawing media, but not ink.'),
 ('womens_clothing', '430310'): (1,
                                 "Furskin apparel and clothing accessories: apparel, but no gender indicated: related, not clearly women's "
                                 'clothing.')}

# concept -> {product_code: rationale}
EXPLICIT_IRRELEVANT: dict[str, dict[str, str]] = {'adhesive': {'391910': 'Self-adhesive plastic film/tape is a different concept from glue (see concept plastic_tape, where glue is the '
                        'hard negative); explicit hard negative.',
              '590610': 'Adhesive tape of rubberised fabric is a tape, not a glue (see concept plastic_tape); explicit hard negative.'},
 'aluminium_scrap': {'470710': "Waste paper: shares the word 'scrap' only."},
 'cotton_tshirts': {'620630': "Women's cotton blouses/shirts (woven): a different garment from a knitted T-shirt.",
                    '620690': "Women's blouses/shirts of other textile materials: different garment."},
 'detergent': {'160100': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '160239': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '160250': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '180631': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '180632': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '180690': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '190230': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '190490': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '190530': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '190590': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '200410': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '210390': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '210420': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '210690': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '271000': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '330499': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '330590': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '330741': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '340399': 'Lubricating preparations: not a cleaning product.',
               '370790': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.',
               '382000': "Shares only the generic word 'preparation' with the request 'detergent and cleaning preparations'; reviewed and "
                         'unrelated.'},
 'dried_fruit': {'080710': 'Fresh melons, not dried fruit.',
                 '121190': 'Medicinal/perfumery plant parts, not an edible dried fruit.',
                 '200990': 'Fruit juices, not dried fruit.',
                 '220290': 'Non-alcoholic beverages, not dried fruit.',
                 '850940': 'Juice extractor appliance, not fruit.'},
 'ferro_alloys': {'730630': 'Non-alloy steel tubes: not a ferro-alloy.',
                  '740721': 'Copper-alloy bars: not a ferro-alloy.',
                  '741220': 'Copper-alloy pipe fittings: not a ferro-alloy.',
                  '760120': 'Unwrought aluminium alloys: a non-ferrous alloy, not a ferro-alloy.'},
 'fur': {'392330': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '392690': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '401699': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '442090': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '442190': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '450490': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '460210': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '460290': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '481820': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '481840': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '560900': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '611030': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '611090': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '630900': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '670490': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '680293': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '680911': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '691190': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '691200': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '711620': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '731829': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '732690': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '761510': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '761690': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '790790': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '800700': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '830241': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '901590': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated.",
         '950490': "Shares only the generic word 'article' with the request 'fur articles'; reviewed and unrelated."},
 'furniture_bedroom': {'442090': "Shares only the generic word 'furniture' with the request 'bedroom furniture'; reviewed and unrelated.",
                       '940360': "Description reads 'other than for office, kitchen or bedroom use': explicitly not bedroom furniture."},
 'furniture_office': {'442090': "Shares only the generic word 'furniture' with the request 'wooden office furniture'; reviewed and "
                                'unrelated.'},
 'ink': {'970110': 'Hand-painted artwork, not ink.'},
 'jewellery': {'442090': 'Wooden caskets/cases for jewellery are containers, not jewellery.'},
 'juice': {'850940': 'Juice extractor appliance: a machine, not a beverage.'},
 'jute': {'520842': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '540794': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '580610': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '580632': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '590390': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '590610': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '600299': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '621050': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated.",
          '650590': "Shares only the generic word 'fabric' with the request 'jute yarn and fabric'; reviewed and unrelated."},
 'knitted_fabric': {'520842': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '531010': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '540794': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '580610': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '580632': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '590390': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '590610': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '621050': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated.",
                    '650590': "Shares only the generic word 'fabric' with the request 'knitted fabric'; reviewed and unrelated."},
 'leather': {'420221': 'Handbag made of leather: an article, not leather material.',
             '640319': 'Sports footwear with leather uppers: an article, not leather material.',
             '640340': 'Safety footwear with leather uppers: an article, not leather material.',
             '640399': 'Footwear with leather uppers: an article, not leather material.'},
 'lubricant': {'160100': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '160239': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '160250': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '180631': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '180632': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '180690': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '190230': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '190490': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '190530': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '190590': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '200410': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '210390': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '210420': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '210690': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '330499': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '330590': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '330741': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '340220': 'Washing/cleaning preparation, not a lubricant.',
               '340290': 'Washing/cleaning preparation, not a lubricant.',
               '370790': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated.",
               '382000': "Shares only the generic word 'preparation' with the request 'lubricating preparations'; reviewed and unrelated."},
 'maize': {'190490': "Description reads 'cereal ... (excluding maize)': explicitly not maize."},
 'mineral_water': {'071022': "Shares only the generic word 'water' with the request 'mineral water'; reviewed and unrelated.",
                   '330300': "Perfumes and toilet waters: 'water' only in the name."},
 'ore': {'640340': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated.",
         '711319': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated.",
         '711590': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated.",
         '711790': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated.",
         '830150': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated.",
         '830241': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated.",
         '830260': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated.",
         '830790': "Shares only the generic word 'metal' with the request 'metal ores'; reviewed and unrelated."},
 'paper_scrap': {'190590': "Shares only the generic word 'paper' with the request 'waste paper'; reviewed and unrelated.",
                 '340119': "Shares only the generic word 'paper' with the request 'waste paper'; reviewed and unrelated.",
                 '481820': "Shares only the generic word 'paper' with the request 'waste paper'; reviewed and unrelated.",
                 '481840': "Shares only the generic word 'paper' with the request 'waste paper'; reviewed and unrelated.",
                 '482110': "Shares only the generic word 'paper' with the request 'waste paper'; reviewed and unrelated.",
                 '482190': "Shares only the generic word 'paper' with the request 'waste paper'; reviewed and unrelated.",
                 '680911': "Shares only the generic word 'paper' with the request 'waste paper'; reviewed and unrelated."},
 'pcb': {'853690': 'Other electrical switching apparatus: not a printed circuit board.'},
 'pet_food': {'160100': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '180631': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '180632': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '180690': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '190230': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '190490': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '190530': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '190590': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '210420': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '210690': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '330210': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated.",
              '850940': "Shares only the generic word 'food' with the request 'pet food for cats and dogs'; reviewed and unrelated."},
 'raw_cotton': {'520842': 'Woven cotton fabric, not raw cotton.',
                '610442': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '610729': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '610910': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '610990': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '611090': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '611592': 'Knitted cotton hosiery, not raw cotton.',
                '620442': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '620462': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '620630': "Shares only the generic word 'cotton' with the request 'raw cotton'; reviewed and unrelated.",
                '630231': 'Cotton bed linen, not raw cotton.'},
 'safety_shoes': {'711319': "Shares only the generic word 'metal' with the request 'safety shoes with metal toe-cap'; reviewed and "
                            'unrelated.',
                  '711590': "Shares only the generic word 'metal' with the request 'safety shoes with metal toe-cap'; reviewed and "
                            'unrelated.',
                  '711790': "Shares only the generic word 'metal' with the request 'safety shoes with metal toe-cap'; reviewed and "
                            'unrelated.',
                  '830150': "Shares only the generic word 'metal' with the request 'safety shoes with metal toe-cap'; reviewed and "
                            'unrelated.',
                  '830241': "Shares only the generic word 'metal' with the request 'safety shoes with metal toe-cap'; reviewed and "
                            'unrelated.',
                  '830260': "Shares only the generic word 'metal' with the request 'safety shoes with metal toe-cap'; reviewed and "
                            'unrelated.',
                  '830790': "Shares only the generic word 'metal' with the request 'safety shoes with metal toe-cap'; reviewed and "
                            'unrelated.'},
 'sesame': {'100590': 'Maize seed/cereal, not sesame.', '121190': 'Medicinal/perfumery plant parts incl. seeds: not sesame.'},
 'sewing_thread': {'540249': "Description reads 'Yarn: (not sewing thread)': synthetic filament yarn is explicitly not sewing thread."},
 'soft_drinks': {'330210': "Shares only the generic word 'drink' with the request 'soft drinks'; reviewed and unrelated."},
 'steel_pipes': {'701110': "Glass tubes/envelopes: shares the word 'tube' only."},
 'sugar': {'040120': "Shares only the generic word 'sugar' with the request 'sugar'; reviewed and unrelated.",
           '200899': "Shares only the generic word 'sugar' with the request 'sugar'; reviewed and unrelated.",
           '200990': "Shares only the generic word 'sugar' with the request 'sugar'; reviewed and unrelated.",
           '220190': "Shares only the generic word 'sugar' with the request 'sugar'; reviewed and unrelated.",
           '220210': "Shares only the generic word 'sugar' with the request 'sugar'; reviewed and unrelated."},
 'switches': {'670419': "'Switches' here are hair pieces: homonym, irrelevant to electrical switches.",
              '670490': "'Switches' here are hair pieces (wig switches): homonym, irrelevant to electrical switches."},
 'terry_fabric': {'520842': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '531010': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '540794': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '580632': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '590390': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '590610': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '600299': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '621050': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated.",
                  '650590': "Shares only the generic word 'fabric' with the request 'terry towelling fabric'; reviewed and unrelated."},
 'used_clothes': {'430310': 'New furskin apparel, not worn (used) clothing.',
                  '430390': 'Furskin articles other than apparel: not worn clothing.'},
 'veg_oil': {'070200': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '071022': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '071290': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '071320': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '120991': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '130212': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '130219': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '200410': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '220290': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '410422': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '460210': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '460290': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated.",
             '850940': "Shares only the generic word 'vegetable' with the request 'vegetable oil'; reviewed and unrelated."},
 'womens_clothing': {'430390': 'Furskin articles OTHER than apparel: not clothing.',
                     '630900': "Worn clothing of unspecified kind and gender: not a women's clothing product."},
 'wood_articles': {'392330': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '392690': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '401699': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '430310': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '430390': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '450490': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '460210': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '460290': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '481820': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '481840': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '560900': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '611030': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '611090': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '630900': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '670490': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '680293': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '680911': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '691190': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '691200': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '711620': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '731829': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '732690': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '761510': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '761690': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '790790': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '800700': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '830241': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '901590': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated.",
                   '950490': "Shares only the generic word 'article' with the request 'wooden articles'; reviewed and unrelated."},
 'wool_yarn': {'520842': "Shares only the generic word 'yarn' with the request 'wool yarn'; reviewed and unrelated.",
               '530720': 'Jute yarn, not wool.',
               '540249': 'Synthetic filament yarn, not wool.',
               '540794': "Shares only the generic word 'yarn' with the request 'wool yarn'; reviewed and unrelated.",
               '560900': 'Cordage/twine articles of other yarns, not wool yarn.',
               '611592': "Shares only the generic word 'yarn' with the request 'wool yarn'; reviewed and unrelated.",
               '701910': "Glass wool/fibres: shares the word 'wool' only."}}

TOTAL_PAIRS = sum(len(v) for v in EXPLICIT_IRRELEVANT.values()) + len(ADDED_MARGINAL)   # the 239 Wave-1 pairs

# Pairs surfaced by the same audit for concepts added in v2 (reviewed the same way).
V2_NEW_IRRELEVANT: dict[str, dict[str, str]] = {
    "coffee_unroasted": {"110710": "Malt (roasted or unroasted malt): shares the word 'roasted' only; not coffee."},
}
for _concept, _pairs in V2_NEW_IRRELEVANT.items():
    EXPLICIT_IRRELEVANT.setdefault(_concept, {}).update(_pairs)
TOTAL_PAIRS_V2 = TOTAL_PAIRS + sum(len(v) for v in V2_NEW_IRRELEVANT.values())

# Borderline judgments kept at grade 0 in the BASELINE. They are NOT applied; ``evalset.sensitivity_grade1_qrels`` builds the
# optional variant (grade 1) for a sensitivity analysis when model comparisons are close.
SENSITIVITY_GRADE1: dict[tuple[str, str], str] = {
    ("furniture_bedroom", "442090"): "wooden articles of furniture not falling in chapter 94 (marquetry, caskets): furniture-like wooden articles",
    ("furniture_office", "442090"): "same product 442090 judged for 'wooden office furniture'",
    ("wood_articles", "450490"): "agglomerated cork articles: nearest plant-material neighbour of 'wooden articles'",
}
