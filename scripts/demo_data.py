"""Curated synthetic demo dataset for EKYCense walkthrough."""

DEMO_SCENARIOS = [
    # --- Exact / High Confidence Matches ---
    {
        "category": "exact_match",
        "narrative": "Standard exact match for a Sri Lankan entity.",
        "query": {"full_name": "Mahinda Rajapaksa", "country": "LK", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Standard exact match for a European entity.",
        "query": {"full_name": "Vladimir Volkov", "country": "RU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Standard exact match for an Arabic entity.",
        "query": {"full_name": "Ahmed Abdullah", "country": "SA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Standard exact match for an East Asian entity.",
        "query": {"full_name": "Li Wei", "country": "CN", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (CIS Region): SANAVBARI NIKITENKO.",
        "query": {"full_name": "SANAVBARI NIKITENKO", "country": "RU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (North America): Arnita Cowan Leff.",
        "query": {"full_name": "Arnita Cowan Leff", "country": "US", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (East Africa): MICHAEL KUAJIEN.",
        "query": {"full_name": "MICHAEL KUAJIEN", "country": "SS", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Middle East): Yasin M. Hussain.",
        "query": {"full_name": "Yasin M. Hussain", "country": "IQ", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Caucasus): CHANTURIA IRAKLI.",
        "query": {"full_name": "CHANTURIA IRAKLI", "country": "GE", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Central Asia): DZHAMBULAT GALIMOV.",
        "query": {"full_name": "DZHAMBULAT GALIMOV", "country": "RU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (North America): Anthony Bamonte.",
        "query": {"full_name": "Anthony Bamonte", "country": "US", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (North America): Renee M. Haas.",
        "query": {"full_name": "Renee M. Haas", "country": "US", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (North Africa): Khalid SBAA.",
        "query": {"full_name": "Khalid SBAA", "country": "MA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Caucasus): Zviad TSEKVAVA.",
        "query": {"full_name": "Zviad TSEKVAVA", "country": "GE", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (East Asia): Kan Chen.",
        "query": {"full_name": "Kan Chen", "country": "CN", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Turkey): Davut YALÇIN.",
        "query": {"full_name": "Davut YALÇIN", "country": "TR", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Oceania): Nicole Maria Paulson.",
        "query": {"full_name": "Nicole Maria Paulson", "country": "AU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (UK): Carol Parker.",
        "query": {"full_name": "Carol Parker", "country": "UK", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (West Africa): AYODEJI D FASONU.",
        "query": {"full_name": "AYODEJI D FASONU", "country": "NG", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (West Africa): EDEDEM EKPENYONG EDEM.",
        "query": {"full_name": "EDEDEM EKPENYONG EDEM", "country": "NG", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Caribbean): ANTOINE CAZEAU.",
        "query": {"full_name": "ANTOINE CAZEAU", "country": "HT", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (North America): Darla Danae Gearhart.",
        "query": {"full_name": "Darla Danae Gearhart", "country": "CA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Patronymic RU): Maslov Alexey Viktorovich.",
        "query": {"full_name": "Maslov Alexey Viktorovich", "country": "RU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Patronymic UA): Baieva Kateryna Mykolayivna.",
        "query": {"full_name": "Baieva Kateryna Mykolayivna", "country": "UA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Patronymic UA): Holoborodko Pavlo Mykolaiovych.",
        "query": {"full_name": "Holoborodko Pavlo Mykolaiovych", "country": "UA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (North America): RENEE MICHELE HAAS.",
        "query": {"full_name": "RENEE MICHELE HAAS", "country": "US", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Patronymic UA): Starovoitov Stanislav Yuriiovych.",
        "query": {"full_name": "Starovoitov Stanislav Yuriiovych", "country": "UA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Spelling Var RU): DZHAMBULAT GALIMOV.",
        "query": {"full_name": "DZHAMBULAT GALIMOV", "country": "RU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Spelling Var GE): CHANTURIA IRAKLII.",
        "query": {"full_name": "CHANTURIA IRAKLII", "country": "GE", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Spelling Var SS): MICHAEL KUAJIAN.",
        "query": {"full_name": "MICHAEL KUAJIAN", "country": "SS", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Short Var US): Arnita Leff.",
        "query": {"full_name": "Arnita Leff", "country": "US", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Pascal Case Var SS): Michael Kuajien.",
        "query": {"full_name": "Michael Kuajien", "country": "SS", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (No Middle Var IQ): Yasin M Hussain.",
        "query": {"full_name": "Yasin M Hussain", "country": "IQ", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Inverted GE): Irakli Chanturia.",
        "query": {"full_name": "Irakli Chanturia", "country": "GE", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Inverted UA): Stanislav Starovoitov.",
        "query": {"full_name": "Stanislav Starovoitov", "country": "UA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Inverted RU): Alexey Maslov.",
        "query": {"full_name": "Alexey Maslov", "country": "RU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (CIS Region): Igor Luzhbin.",
        "query": {"full_name": "Igor Luzhbin", "country": "RU", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (CIS Region): Ihor Luzhbin.",
        "query": {"full_name": "Ihor Luzhbin", "country": "UA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (CIS Region): Pavel Holoborodko.",
        "query": {"full_name": "Pavel Holoborodko", "country": "UA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Short Var NG): Ayodeji Fasonu.",
        "query": {"full_name": "Ayodeji Fasonu", "country": "NG", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Short Var NG): Ededem Edem.",
        "query": {"full_name": "Ededem Edem", "country": "NG", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Caribbean): Antoine Cazeau.",
        "query": {"full_name": "Antoine Cazeau", "country": "HT", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Short Var CA): Darla Gearhart.",
        "query": {"full_name": "Darla Gearhart", "country": "CA", "top_k": 5}
    },
    {
        "category": "exact_match",
        "narrative": "Global exact match (Short Var US): Michelle Haas.",
        "query": {"full_name": "Michelle Haas", "country": "US", "top_k": 5}
    },

    # --- Sinhala Transliteration / Fuzzy (v/w, th/t, vowel variations) ---
    {
        "category": "transliteration_match",
        "narrative": "Native Sinhala script query.",
        "query": {"full_name": "මහින්ද රාජපක්ෂ", "country": "LK", "top_k": 5}
    },
    {
        "category": "transliteration_match",
        "narrative": "Vowel variation (Nimal vs Neemal).",
        "query": {"full_name": "Neemal Silva", "country": "LK", "top_k": 5}
    },
    {
        "category": "transliteration_match",
        "narrative": "Consonant variation (v vs w).",
        "query": {"full_name": "Withanage Priyantha", "country": "LK", "top_k": 5}
    },
    {
        "category": "transliteration_match",
        "narrative": "Surname variation (sh vs s).",
        "query": {"full_name": "Mahinda Rajapaksha", "country": "LK", "top_k": 5}
    },
    {
        "category": "transliteration_match",
        "narrative": "Complex 'Ge' name component variation.",
        "query": {"full_name": "Rajapakse Mudiyanselage", "country": "LK", "top_k": 5}
    },

    # --- Arabic / Cyrillic / CJK Transliteration ---
    {
        "category": "cross_script_match",
        "narrative": "Cyrillic script query.",
        "query": {"full_name": "Алексей Смирнов", "country": "RU", "top_k": 5}
    },
    {
        "category": "cross_script_match",
        "narrative": "Cyrillic-Latin transliteration variation (y vs i).",
        "query": {"full_name": "Dmitriy Ivanov", "country": "RU", "top_k": 5}
    },
    {
        "category": "cross_script_match",
        "narrative": "Arabic script query.",
        "query": {"full_name": "محمد عبد الله", "country": "SA", "top_k": 5}
    },
    {
        "category": "cross_script_match",
        "narrative": "Arabic-Latin vowel variation (e/a).",
        "query": {"full_name": "Ahmad Abdallah", "country": "SA", "top_k": 5}
    },
    {
        "category": "cross_script_match",
        "narrative": "Pinyin-Latin variation (Lee/Li).",
        "query": {"full_name": "Lee Wei", "country": "CN", "top_k": 5}
    },

    # --- Partial Matches / Initials (Analyst Review Heavies) ---
    {
        "category": "partial_match_review",
        "narrative": "Single initial match requiring manual verification.",
        "query": {"full_name": "M. Rajapaksa", "country": "LK", "top_k": 5}
    },
    {
        "category": "partial_match_review",
        "narrative": "Multiple initials leading to potential candidates.",
        "query": {"full_name": "N.S. Rajapaksa", "country": "LK", "top_k": 5}
    },
    {
        "category": "partial_match_review",
        "narrative": "Surname followed by initial.",
        "query": {"full_name": "Mudiyanselage M.", "country": "LK", "top_k": 5}
    },
    {
        "category": "partial_match_review",
        "narrative": "First name drop, keeping long house name.",
        "query": {"full_name": "Mudiyanselage", "country": "LK", "top_k": 5}
    },

    # --- Transpositions & Formatting ---
    {
        "category": "explainability_showcase",
        "narrative": "Surname-First transposition.",
        "query": {"full_name": "Rajapaksa Mahinda", "country": "LK", "top_k": 5}
    },
    {
        "category": "explainability_showcase",
        "narrative": "Comma-separated formatting (Last, First).",
        "query": {"full_name": "Silva, Nimal", "country": "LK", "top_k": 5}
    },
    {
        "category": "explainability_showcase",
        "narrative": "Inverted initials format.",
        "query": {"full_name": "Perera, P.", "country": "LK", "top_k": 5}
    },

    # --- False Positive Avoidance (Hard Cases) ---
    {
        "category": "false_positive_avoidance",
        "narrative": "Similar sounding but distinct identity (male vs female common name).",
        "query": {"full_name": "Samantha Kumara", "country": "LK", "top_k": 5}
    },
    {
        "category": "false_positive_avoidance",
        "narrative": "Common surname, common given name, different person.",
        "query": {"full_name": "Sunil Perera", "country": "LK", "top_k": 5}
    },
    {
        "category": "false_positive_avoidance",
        "narrative": "Global common name collision (John Smith).",
        "query": {"full_name": "John Smith", "country": "US", "top_k": 5}
    },

    # --- Diversity & Breadth (South Asia / Global) ---
    {
        "category": "transliteration_match",
        "narrative": "Indian name vowel lengthening (Ravee/Ravi).",
        "query": {"full_name": "Ravee Shankar", "country": "IN", "top_k": 5}
    },
    {
        "category": "transliteration_match",
        "narrative": "North Indian name suffix variation (sing/singh).",
        "query": {"full_name": "Arjoon Sing", "country": "IN", "top_k": 5}
    },
    {
        "category": "transliteration_match",
        "narrative": "Tamil name transliteration (Selvam/Shelvam).",
        "query": {"full_name": "Shelvam", "country": "LK", "top_k": 5}
    },
    {
        "category": "transliteration_match",
        "narrative": "Complex multisyllabic Sinhala name (Adaraachchi).",
        "query": {"full_name": "Kaamal Adaraachchi", "country": "LK", "top_k": 5}
    },

    # --- Targeted No Matches (Zero Positives) ---
    {
        "category": "no_match",
        "narrative": "Clean negative: Random common name (English).",
        "query": {"full_name": "Alice Wonderland", "country": "UK", "top_k": 5}
    },
    {
        "category": "no_match",
        "narrative": "Clean negative: Local developer name.",
        "query": {"full_name": "Senitha Lanerolle", "country": "LK", "top_k": 5}
    },
    {
        "category": "no_match",
        "narrative": "Clean negative: Randomized character string.",
        "query": {"full_name": "Xyzabc Qwerty", "country": "US", "top_k": 5}
    },
    {
        "category": "no_match",
        "narrative": "Clean negative: Common non-target name.",
        "query": {"full_name": "Nuwan Perera", "country": "LK", "top_k": 5}
    }
]
