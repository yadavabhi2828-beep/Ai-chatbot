
# Core Manual FAQs
# These are checked before RAG to ensure high-quality, instant answers.

FAQ_DATA = {
    "first session": {
        "keywords": ["first session", "first visit", "what happens in", "expect"],
        "answer": """**Your First Visit - What to Expect:**
1. **Discussion:** We listen to your history, symptoms, and goals.
2. **Assessment:** A physical check of movement, strength, and pain points to find the root cause.
3. **Information:** We explain your condition and the proposed plan in simple terms.
4. **Treatment:** Simple initial relief techniques (if safe/appropriate) to make you feel better.
5. **Plan:** A personalized care roadmap is created just for you.

Rest assured, our goal is to make you comfortable and start your recovery journey."""
    },
    "timings": {
        "keywords": ["timings", "opening hours", "open today", "schedule", "when are you open"],
        "answer": """**Clinic Timings:**
- Monday to Saturday: 09:00 AM – 07:00 PM
- Sunday: Closed"""
    },
    "appointment": {
        "keywords": ["book", "appointment", "consultation", "schedule a visit", "contact"],
        "answer": """**Book an Appointment:**
You can book your session by calling us directly at **+91-9876543210**.
We recommend calling during working hours (Mon-Sat, 9AM-7PM) to ensure immediate confirmation."""
    },
    "fees": {
        "keywords": ["cost", "price", "fees", "charges", "expensive"],
        "answer": """**Consultation Fees:**
Our charges vary based on the treatment required. Please contact best to verify the latest consultation fees directly at +91-9876543210."""
    },
    # "services": {
    #     "keywords": ["services", "treatment list", "what do you treat", "offer"],
    #     "answer": """**Our Services Include:**
    # - Orthopedic & Neuro Physiotherapy
    # - Sports Injury Rehabilitation
    # - Pediatric & Geriatric Care
    # - Post-Operative Rehab
    # - Manual Therapy & Dry Needling
    # - Weight Loss Programs"""
    # },
    "home visit": {
        "keywords": ["home visit", "home therapy", "come to my house"],
        "answer": """**Home Visits:**
Yes, we offer home physiotherapy sessions for patients who cannot travel to the clinic. Please call **+91-9876543210** to check availability in your area."""
    }
}

def check_faq(query):
    query = query.lower()
    best_match = None
    max_score = 0
    
    for key, data in FAQ_DATA.items():
        score = 0
        for kw in data["keywords"]:
            if kw in query:
                score += 1
        
        if score > max_score:
            max_score = score
            best_match = data["answer"]
            
    # Threshold: At least one strong keyword match needed
    if max_score > 0:
        return best_match
    return None
