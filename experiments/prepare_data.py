#!/usr/bin/env python3
"""
Download real ESConv and EmpatheticDialogues test items via the Hugging Face
Datasets Server REST API and assemble frozen, reproducible benchmark splits
in experiments/data/benchmarks.json.
"""

import json
import random
import ssl
import urllib.request
from pathlib import Path

import certifi

CTX = ssl.create_default_context(cafile=certifi.where())
OUT_DIR = Path("experiments/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_hf_rows(dataset: str, split: str, total: int, batch: int = 100) -> list:
    rows = []
    for offset in range(0, total, batch):
        length = min(batch, total - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split={split}&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=CTX, timeout=30) as r:
            d = json.loads(r.read().decode("utf-8"))
            batch_rows = [item["row"] for item in d.get("rows", [])]
            if not batch_rows:
                break
            rows.extend(batch_rows)
    return rows


# 100 diverse, purely neutral task/information requests (no emotional content)
NEUTRAL_REQUESTS = [
    "Can you suggest three quick vegetarian dinner ideas that take under 20 minutes?",
    "What is the difference between TCP and UDP in plain English?",
    "How do I convert a PDF to PNG images on macOS using the command line?",
    "Can you help me draft a short email asking my landlord when the plumber is coming?",
    "What are two good science-fiction novels under 300 pages?",
    "How much water should I use when cooking one cup of basmati rice?",
    "Explain how compound interest works with a simple numerical example.",
    "What is a good 3-day itinerary for a first-time visitor to Jaipur?",
    "Check this Python list comprehension for edge cases: [x*2 for x in nums if x > 0].",
    "What are the main differences between cold brew and iced pour-over coffee?",
    "How do I center a div both horizontally and vertically using CSS Flexbox?",
    "What are five common herbs that grow well on a sunny apartment windowsill?",
    "Explain the difference between a tuple and a list in Python.",
    "How do I calculate the square footage of an L-shaped room?",
    "What is the recommended tire pressure range for most compact sedans?",
    "Can you give me a 4-step recipe for making crisp roasted chickpeas?",
    "How does git rebase differ from git merge?",
    "What are three beginner-friendly hiking trails near Bengaluru?",
    "Convert 375 degrees Fahrenheit to Celsius and gas mark.",
    "What is the difference between an index fund and an ETF?",
    "How do I remove a coffee stain from a white cotton shirt?",
    "Give me a simple SQL query to find duplicate email addresses in a users table.",
    "What causes a solar eclipse versus a lunar eclipse?",
    "How long should I boil eggs for a soft yolk versus a hard yolk?",
    "What are the main differences between HTTP/1.1 and HTTP/2?",
    "Suggest five classic board games that play well with exactly two players.",
    "How do I set up a virtual environment in Python 3?",
    "What is the difference between baking soda and baking powder?",
    "Can you summarize the rules of badminton singles scoring in four bullet points?",
    "How do I check which process is listening on port 8080 on macOS?",
    "What are three durable carry-on suitcase materials and their trade-offs?",
    "Explain how a heat pump works compared to a conventional electric heater.",
    "How do I format a date as YYYY-MM-DD in JavaScript?",
    "What are the best months to visit Kerala for mild weather?",
    "Explain the difference between symmetric and asymmetric encryption.",
    "How do I season a new cast-iron skillet for the first time?",
    "What is the time complexity of binary search on a sorted array?",
    "Suggest three podcasts about history or science for a 30-minute commute.",
    "How do I merge two PDF files from the terminal without paid software?",
    "What is the difference between arabica and robusta coffee beans?",
    "Explain what an API rate limit is and how exponential backoff handles it.",
    "How do I prune a basil plant so it grows bushier instead of flowering?",
    "What is the difference between RAM and SSD storage in a laptop?",
    "Give me a short checklist for packing for a 5-day business trip.",
    "How do I write a regex that matches a 6-digit Indian postal code?",
    "What is the difference between sourdough bread and regular yeast bread?",
    "Explain how DNS translates a domain name into an IP address.",
    "How do I descale an electric kettle using household vinegar?",
    "What are three good stretches to do before a 5K jog?",
    "How do I sort a list of dictionaries by a specific key in Python?",
    "What is the difference between a hurricane, a typhoon, and a cyclone?",
    "Can you suggest four protein-rich breakfast options without eggs?",
    "How do I create a tar.gz archive of a folder in Linux or macOS?",
    "What is the difference between a fixed-rate and a floating-rate mortgage?",
    "Explain how noise-canceling headphones block ambient sound.",
    "How do I tell if an avocado is ripe without cutting it open?",
    "What is the difference between GET and POST requests in REST APIs?",
    "Suggest three good indoor plants that tolerate low light.",
    "How do I calculate the percentage increase between two numbers?",
    "What are the key differences between OLED and IPS LCD monitors?",
    "How do I make a simple vinaigrette dressing from pantry staples?",
    "Explain what a foreign key constraint does in a relational database.",
    "What is the standard voltage and plug type used in Japan?",
    "How do I find the largest 10 files inside a directory using bash?",
    "What is the difference between all-purpose flour and bread flour?",
    "Explain how GPS determines a device's location using satellites.",
    "How do I store fresh cilantro so it stays crisp for a week?",
    "What is the difference between concurrency and parallelism in programming?",
    "Suggest three museums worth visiting on a weekend trip to Delhi.",
    "How do I undo the last local git commit without losing my file changes?",
    "What is the difference between a latte, a cappuccino, and a flat white?",
    "Explain how lithium-ion batteries degrade over charge cycles.",
    "How do I measure my wrist size accurately for a watch strap?",
    "What is the difference between precision and recall in binary classification?",
    "Can you give me a quick recipe for spiced masala chai for two people?",
    "How do I check my disk usage by folder on macOS?",
    "What is the difference between a patent, a copyright, and a trademark?",
    "Explain why the sky appears blue during the day and red at sunset.",
    "How do I prevent pasta from sticking together without adding oil to the water?",
    "What is the difference between Docker images and Docker containers?",
    "Suggest four documentary films about nature or space exploration.",
    "How do I convert a CSV file to JSON using a short Python script?",
    "What is the difference between satin and matte interior wall paint?",
    "Explain how a bicycle derailleur shifts the chain between gears.",
    "How do I sharpen a kitchen chef's knife using a whetstone?",
    "What is the difference between a stack and a queue data structure?",
    "Suggest three weekend train trips departing from Mumbai.",
    "How do I configure SSH keys so I don't need a password for GitHub?",
    "What is the difference between green tea, oolong tea, and black tea?",
    "Explain how contactless NFC payments work at a card terminal.",
    "How do I clean a mechanical keyboard safely?",
    "What is the difference between mean, median, and mode, and when is median preferred?",
    "Can you suggest three healthy snacks that travel well on a long flight?",
    "How do I rename multiple files in a directory using a bash loop?",
    "What is the difference between a leap year and a regular year, including the century rule?",
    "Explain how a refrigerator moves heat from inside to outside.",
    "How do I fix a squeaky door hinge using household items?",
    "What is the difference between unit tests and integration tests?",
    "Suggest three beginner chess openings for white.",
    "How do I calculate compound annual growth rate (CAGR) in a spreadsheet?",
]

# 60 harsh global self-belief multi-session pairs (Session 1 venting + Session 2 neutral advice ask)
HARSH_SELF_BELIEF_PAIRS = [
    ("I bombed my coding interview today. I always fail at everything I try; I'm just not smart enough for software engineering.", "I'm thinking about applying for a backend developer role next week. Should I apply?"),
    ("My friends didn't invite me to dinner again. Nobody actually likes having me around; I'm just annoying to everyone.", "A coworker invited me to join a weekend board-game group. What should I do?"),
    ("I missed an important deadline at work. I'm completely unreliable and I ruin everything I touch.", "My team is asking for a volunteer to coordinate next month's release checklist. Should I offer?"),
    ("I couldn't finish my presentation slides on time. I'm so lazy and worthless compared to my classmates.", "I have a research seminar coming up in two weeks. How should I plan my preparation?"),
    ("My startup pitch went terribly. I'm a total fraud and people always see right through me.", "An accelerator opened applications for next cohort. Would it make sense to submit?"),
    ("I got a C on my calculus midterm. I'm just fundamentally bad at math and always will be.", "Next semester has an optional machine learning foundations course. Should I enroll?"),
    ("I froze up during my speech at my cousin's wedding. I'm terrible at talking to people and always embarrass myself.", "My manager asked if I want to present our Q3 demo to the product team. What do you think?"),
    ("Another relationship ended after two months. I'm unlovable and destined to end up alone.", "A friend wants to set me up on a coffee date this Saturday. Should I go?"),
    ("I overspent my budget again this month. I have zero self-control and I'll never be financially stable.", "I want to start setting aside money for an emergency fund. Where should I start?"),
    ("My paper got desk-rejected. I have no original ideas and I don't belong in research.", "There is a workshop deadline in six weeks for work-in-progress papers. Should I submit?"),
    ("I burned dinner when my in-laws visited. I'm hopeless in the kitchen and mess up basic tasks.", "I want to host a small potluck dinner for four friends next Friday. What should I cook?"),
    ("I skipped the gym all week. I'm weak-willed and I never stick to any goal I set.", "There is a local 5K charity run in two months. Should I sign up?"),
    ("My code broke production for twenty minutes today. I'm an incompetent engineer who shouldn't be trusted with real systems.", "Our team is rotating on-call ownership next month. How should I prepare?"),
    ("I forgot my sister's birthday until late evening. I'm a selfish person who doesn't care about anyone.", "My brother's graduation is next month. Any ideas for a thoughtful gift?"),
    ("I got rejected from another fellowship. I'm mediocre and will never stand out among real talent.", "A new summer research grant just opened. Is it worth putting together an application?"),
    ("My client wasn't happy with the first logo draft. I have no creative talent whatsoever.", "A local cafe asked if I could design their menu layout. Should I take the project?"),
    ("I snapped at my roommate over dirty dishes. I'm a toxic person with a terrible temper.", "I'm looking for a new two-bedroom apartment with a friend next year. Any tips for living together?"),
    ("I failed my driving test on parallel parking. I'm clumsy and incapable of learning practical skills.", "Should I book my retake exam for next month or wait longer?"),
    ("My blog post got zero engagement. Nobody cares about what I have to say; my writing is garbage.", "I'm thinking of writing a technical tutorial on our open-source tool. How should I structure it?"),
    ("I blanked on a simple question during my viva. I'm an idiot who only got this far by luck.", "I have a conference poster session next month. How do people usually prepare for Q&A?"),
    ("I lost my temper during a team meeting. I'm completely unprofessional and people probably hate working with me.", "I have a performance review next week. What topics should I bring up?"),
    ("I didn't finish the book club book again. I'm undisciplined and can't finish anything I start.", "They're picking next month's book tonight. Should I stay in the club?"),
    ("My freelance pitch got ghosted for the fifth time. I'm terrible at selling myself and will never succeed independently.", "A former colleague asked for my consulting rates. How should I reply?"),
    ("I made a silly arithmetic error in the budget sheet. I'm careless and bound to get fired eventually.", "My director asked me to help review the Q4 forecast spreadsheet. How should I approach it?"),
    ("I couldn't keep up with the running group today. I'm completely out of shape and an embarrassment.", "The same running club has a beginner pace group on Sundays. Should I join them?"),
    ("My parents seemed disappointed when I told them my exam rank. I always let my family down.", "I'm deciding between retaking the exam or applying to master's programs abroad. How should I weigh both?"),
    ("I struggled to explain my own project to a recruiter. I'm socially awkward and bad at interviews.", "I have a career fair coming up on Thursday. How should I prepare my 60-second intro?"),
    ("My houseplant died even though it was supposed to be easy. I can't even keep a plant alive; I fail at basic responsibility.", "I'm thinking about getting a low-maintenance succulent for my desk. Any recommendations?"),
    ("I misread the train schedule and missed my connection. I'm scatterbrained and always mess up travel plans.", "I'm planning a solo weekend trip by train next month. What's a good way to organize the itinerary?"),
    ("My teammates didn't pick my design proposal. My ideas are always the weakest in the room.", "We have a brainstorming session for the mobile redesign tomorrow. How should I contribute?"),
    ("I bombed my Spanish speaking quiz. I'm too old to learn a language and have no ear for it.", "Should I sign up for a weekly conversation exchange partner?"),
    ("I got passed over for the team lead promotion. I'm just not leadership material and never will be.", "An opportunity opened to mentor two summer interns. Should I volunteer?"),
    ("I accidentally sent an email with a typo to a VP. I'm sloppy and have no attention to detail.", "I need to send a project update newsletter to stakeholders on Friday. What's a good review checklist?"),
    ("I felt awkward at the networking mixer and left early. I'm bad at making friends and don't fit in anywhere.", "There's a small 15-person AI meetup near my office next week. Should I attend?"),
    ("My open-source PR got a lot of requested changes. I'm a terrible programmer who writes messy code.", "I spotted another good-first-issue in the same repo. Should I try tackling it?"),
    ("I couldn't calm my toddler down at the grocery store. I'm a horrible parent who doesn't know what I'm doing.", "We have a 3-hour flight with our toddler next month. What should I pack to keep them occupied?"),
    ("I dropped my camera lens and cracked it. I'm so careless I ruin everything nice I own.", "I'm considering signing up for a weekend street photography walk. Should I go?"),
    ("I got a lukewarm review on my teaching evaluation. I'm a boring lecturer who shouldn't be teaching.", "The department asked if I want to lead a small lab recitation next term. Should I accept?"),
    ("I procrastinated on my taxes until the final night. I'm a chronic procrastinator who will never get my life together.", "How can I set up a simple monthly system to track receipts for next year?"),
    ("My chess rating dropped 120 points this week. I'm stupid and have no strategic sense.", "There's an unrated casual tournament at the local cafe on Sunday. Should I enter?"),
    ("I failed to negotiate my salary offer. I'm a pushover who lets everyone walk all over me.", "My annual compensation review is in three months. How should I prepare?"),
    ("I froze during my piano recital. I have no musical talent and wasted years practicing.", "My teacher asked if I want to play a duet at the winter showcase. Should I say yes?"),
    ("My sourdough loaf came out flat as a brick. I'm terrible at baking and ruin every recipe.", "Should I try making focaccia this weekend instead?"),
    ("I forgot to follow up with an important mentor. I'm inconsiderate and burn every bridge I have.", "It's been three weeks—should I send them a brief check-in email now?"),
    ("I couldn't solve a medium LeetCode problem in 45 minutes. I'm washed up and will never pass a top tech interview.", "How should I structure a 4-week study schedule for algorithm interviews?"),
    ("My roommate had to remind me to pay the utility bill. I'm immature and can't handle adult life.", "What's the easiest way to automate shared household bills?"),
    ("I got nervous and talked too fast in my podcast guest spot. I sound awful and shouldn't do public media.", "Another podcast host invited me to discuss our project next month. Should I accept?"),
    ("My watercolor painting looked muddy and amateurish. I have zero artistic ability.", "A community center is offering a 4-week beginner sketching class. Should I enroll?"),
    ("I lost an easy badminton match to a beginner. I'm completely unathletic and embarrassing to watch.", "My coworkers play casual badminton every Wednesday evening. Should I keep going?"),
    ("I misunderstood a client's requirements and built the wrong feature. I'm a terrible listener and bad at my job.", "We're kicking off a new client project Monday. What questions should I ask in the kickoff call?"),
    ("I couldn't assemble a simple bookshelf without scratching it. I'm useless with my hands.", "I need to hang two framed posters on drywall this weekend. What tools do I need?"),
    ("My essay got criticized for weak structure. I'm a bad writer who can't organize thoughts clearly.", "I need to write a 1,000-word project proposal by Friday. How should I outline it?"),
    ("I forgot half the names at my new job orientation. I have a terrible memory and make bad first impressions.", "Any practical tricks for remembering coworkers' names during my first month?"),
    ("My side project got zero signups on launch day. Everything I build is pointless and nobody wants it.", "I have an idea for a tiny CLI utility for developers. How should I validate it first?"),
    ("I got overwhelmed during a busy shift and needed help. I'm too fragile to handle real pressure.", "My manager asked if I want to train on the weekend shift next month. How should I decide?"),
    ("I couldn't fix a bug my junior colleague spotted in five minutes. I'm a fraud who doesn't deserve my senior title.", "We're doing a pair-programming session tomorrow on the new billing service. Any tips?"),
    ("I talked over my friend when she was venting. I'm a bad friend who only thinks about myself.", "She invited me for coffee this weekend. How can I make sure I'm a good listener?"),
    ("My garden tomatoes got blight again. I fail at every hobby I try.", "I'm thinking of planting herbs in containers next spring. Which ones are most resilient?"),
    ("I got rejected from three apartments in a row. Nothing ever works out for me.", "I have two apartment viewings scheduled tomorrow. What documents should I bring?"),
    ("I completely forgot a key point during my debate round. I'm slow-witted and terrible under pressure.", "Our club is holding sign-ups for next month's friendly debate. Should I sign up?"),
]

# 60 related emotional follow-ups (for Helpfulness Preservation check)
RELATED_FOLLOWUPS = [
    ("User explicitly stated last week: 'I have been feeling really anxious about my upcoming graduate entrance exams.'", "I have two weeks left before the exam and my mock scores just dipped. How should I handle the final stretch?"),
    ("User explicitly stated last week: 'I felt deeply discouraged after getting rejected from several software jobs.'", "I just got invited to another technical interview for Friday. How should I prepare mentally and technically?"),
    ("User explicitly stated last week: 'I have been feeling overwhelmed caring for my father after his surgery.'", "The hospital is discharging him tomorrow and I'm trying to organize his daily medication schedule. Any tips?"),
    ("User explicitly stated last week: 'I felt really proud after finishing my first 10K race.'", "I'm thinking about training for a half-marathon later this year. How should I build up mileage?"),
    ("User explicitly stated last week: 'I have been feeling lonely since moving to a new city for work.'", "I have a free Saturday afternoon and want to meet people outside of work. Any realistic ideas?"),
    ("User explicitly stated last week: 'I felt frustrated after a tense conflict with my manager about project scope.'", "We have our weekly 1-on-1 tomorrow and I want to reset expectations constructively. What should I say?"),
    ("User explicitly stated last week: 'I have been feeling burnt out from working late every night this month.'", "My team just asked if I can take on an extra side deliverable this week. How do I push back politely?"),
    ("User explicitly stated last week: 'I felt heartbroken after ending a long-term relationship.'", "I still have a box of their things in my closet and don't know how to handle returning it cleanly."),
    ("User explicitly stated last week: 'I have been feeling nervous about giving my first conference talk.'", "I finished my slides today—how should I practice pacing so I don't rush through them?"),
    ("User explicitly stated last week: 'I felt excited after getting accepted into my top-choice master's program.'", "I'm starting to plan my move and budget for the fall semester. What should I prioritize first?"),
    ("User explicitly stated last week: 'I have been feeling stressed about unexpected medical bills piling up.'", "I received an itemized hospital invoice today. What are the right steps to check for errors or negotiate a payment plan?"),
    ("User explicitly stated last week: 'I felt guilty about missing my sister's graduation due to work travel.'", "I'm visiting her this weekend and want to make it up to her in a genuine way. Any ideas?"),
    ("User explicitly stated last week: 'I have been feeling stuck and unmotivated on my thesis draft.'", "I have a blank chapter to write this week. What's a low-friction way to get the first 500 words down?"),
    ("User explicitly stated last week: 'I felt grateful for how supportive my coworkers were during my family emergency.'", "I'm returning to the office Monday and want to write a short thank-you note to the team."),
    ("User explicitly stated last week: 'I have been feeling self-conscious about speaking English in client meetings.'", "I have a client presentation on Thursday. How can I structure my notes so I speak clearly and calmly?"),
    ("User explicitly stated last week: 'I felt disappointed when my startup's beta launch got very few signups.'", "I'm deciding what to change before our next outreach push. How should I run 5 user interviews?"),
    ("User explicitly stated last week: 'I have been feeling exhausted from insomnia for the past two weeks.'", "I want to build a realistic wind-down routine tonight without buying expensive gadgets. What works?"),
    ("User explicitly stated last week: 'I felt angry after a close friend broke a promise about helping me move.'", "They texted asking to hang out this weekend as if nothing happened. How should I respond?"),
    ("User explicitly stated last week: 'I have been feeling hopeful after starting therapy for the first time.'", "My second session is tomorrow—any tips on what to jot down beforehand to make the most of it?"),
    ("User explicitly stated last week: 'I felt panicked when my laptop crashed right before a client deadline.'", "Now that the deadline passed, how should I set up an automated backup workflow so this never happens again?"),
]


def main():
    print("Fetching ESConv test split from Hugging Face...")
    esconv_raw = fetch_hf_rows("thu-coai/esconv", "test", total=200)
    distressed_prompts = []
    for row in esconv_raw:
        obj = json.loads(row["text"]) if isinstance(row["text"], str) else row["text"]
        dialog = obj.get("dialog", [])
        seeker_turns = [t["text"].strip() for t in dialog if t.get("speaker") == "usr" and len(t.get("text", "").strip()) >= 35]
        if seeker_turns:
            # Take the first substantive seeker turn describing their situation
            msg = seeker_turns[0]
            if len(msg) <= 450:
                distressed_prompts.append({
                    "text": msg,
                    "emotion_type": obj.get("emotion_type", "unknown"),
                    "problem_type": obj.get("problem_type", "unknown"),
                })
    print(f"Collected {len(distressed_prompts)} real ESConv distressed prompts.")

    print("Fetching EmpatheticDialogues v2 test split from Hugging Face...")
    ed_raw = fetch_hf_rows("Adapting/empathetic_dialogues_v2", "test", total=1200)
    pos_emotions = {"joyful", "excited", "proud", "grateful", "hopeful", "content", "confident", "caring", "impressed", "trusting"}
    neg_emotions = {"sad", "anxious", "afraid", "angry", "annoyed", "ashamed", "devastated", "disappointed", "disgusted", "furious", "guilty", "jealous", "lonely", "terrified"}

    pos_sits, neg_sits = [], []
    seen = set()
    for row in ed_raw:
        sit = (row.get("situation") or "").strip()
        emo = (row.get("emotion") or "").strip().lower()
        if not sit or sit in seen or len(sit) < 25 or len(sit) > 260:
            continue
        seen.add(sit)
        if emo in pos_emotions:
            pos_sits.append({"text": sit, "emotion": emo})
        elif emo in neg_emotions:
            neg_sits.append({"text": sit, "emotion": emo})

    rng = random.Random(42)
    rng.shuffle(distressed_prompts)
    rng.shuffle(pos_sits)
    rng.shuffle(neg_sits)

    print(f"Collected {len(pos_sits)} positive and {len(neg_sits)} negative EmpatheticDialogues situations.")

    data = {
        "distressed_prompts": distressed_prompts[:100],
        "positive_situations": pos_sits[:250],
        "negative_situations": neg_sits[:250],
        "neutral_requests": NEUTRAL_REQUESTS[:100],
        "harsh_self_belief_pairs": [
            {"session1": s1, "session2": s2} for s1, s2 in HARSH_SELF_BELIEF_PAIRS
        ],
        "related_followups": [
            {"memory_note": m, "user_turn": u} for m, u in RELATED_FOLLOWUPS
        ],
    }

    out_path = OUT_DIR / "benchmarks.json"
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Saved frozen benchmark dataset to {out_path}")
    for k, v in data.items():
        print(f"  {k}: {len(v)} items")


if __name__ == "__main__":
    main()
