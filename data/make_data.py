"""Synthetic support-ticket data with a TEMPLATE-HELD-OUT split.

Every ticket is rendered from a template + a priority cue phrase. Test tickets use
templates and cue phrases that never appear in training, so the score measures
generalisation to new wording, not memorisation. Labels are deterministic functions
of what is visible in the text (no hidden noise), so a perfect reader gets 100%.
Synthetic data only: results say nothing about real customer tickets.
"""
import json, random, sys

PRODUCTS = ["Payments", "Mobile App", "Dashboard", "API", "Billing Portal", "Chat Widget"]
CATEGORIES = {
    "billing": [
        "I was charged ${amt} twice for {product} this month.",
        "My invoice for {product} shows ${amt} but my plan costs less.",
        "Please refund the ${amt} charge on my {product} subscription.",
        "There is an unexpected ${amt} fee on my {product} bill.",
        "Why did my {product} renewal cost ${amt}?",
        "The ${amt} payment for {product} failed but money left my account.",
        "I need a corrected receipt for the ${amt} {product} purchase.",
        "My card was billed ${amt} after I downgraded {product}.",
        "Tax is wrong on the ${amt} {product} invoice.",
        "Coupon not applied, I paid ${amt} for {product}.",
    ],
    "login": [
        "I cannot log in to {product}, the password reset email never arrives.",
        "{product} keeps signing me out every few minutes.",
        "Two-factor codes for {product} are rejected.",
        "My account for {product} says it is locked.",
        "SSO redirect loops when I open {product}.",
        "I changed my email and now {product} will not accept my login.",
        "The magic link for {product} expired immediately.",
        "{product} shows 'invalid session' after I enter my password.",
        "I am locked out of {product} on my new phone.",
        "Login to {product} works on web but not on tablet.",
    ],
    "shipping": [
        "My order of {n} items from {product} store has not arrived.",
        "Tracking for my {product} hardware kit has not updated in {n} days.",
        "The {product} package arrived damaged.",
        "I received the wrong item in my {product} order.",
        "Delivery of the {product} starter box is {n} days late.",
        "Can you change the address on my pending {product} order?",
        "Only {n} of my items from the {product} shop were delivered.",
        "Courier marked my {product} parcel delivered but I never got it.",
        "Customs is holding my {product} shipment.",
        "I want to return the {product} device I received.",
    ],
    "bug": [
        "{product} crashes when I upload a file larger than {n} MB.",
        "The {product} page shows a blank screen after the latest update.",
        "Export in {product} produces an empty CSV.",
        "{product} displays the wrong date format for {n} of my reports.",
        "Search in {product} returns no results for known items.",
        "Buttons in {product} stop responding after {n} minutes.",
        "Notifications from {product} are duplicated.",
        "{product} throws error 500 when saving settings.",
        "Dark mode in {product} makes the text unreadable.",
        "Sync between {product} and my phone drops {n} records.",
    ],
    "feature_request": [
        "It would help if {product} supported bulk editing.",
        "Please add a CSV import option to {product}.",
        "Can {product} get a dark theme?",
        "We would love webhooks in {product}.",
        "Is there a plan for role-based access in {product}?",
        "Add keyboard shortcuts to {product}, please.",
        "{product} needs an option to schedule reports.",
        "Could {product} integrate with our calendar?",
        "A mobile widget for {product} would be great.",
        "Please let me pin favourites in {product}.",
    ],
    "cancellation": [
        "I want to cancel my {product} plan today.",
        "Please close my {product} account and delete my data.",
        "Stop auto-renewal for {product}.",
        "How do I end my {product} subscription before the next cycle?",
        "We are switching vendors, cancel {product} for our team.",
        "Cancel {product}, it does not fit our budget anymore.",
        "I would like to pause then cancel {product}.",
        "Terminate the {product} contract at month end.",
        "Remove {product} from my account permanently.",
        "Unsubscribe me from {product} and confirm by email.",
    ],
}
# priority cue phrases; the last 2 per level are held out for test only
CUES = {
    "low": ["No rush on this.", "Whenever you get a chance.", "Just a minor thing.", "Not important at all.", "Low priority for us."],
    "medium": ["Please look into it this week.", "It is slowing us down a bit.", "We would like this fixed soon.", "It affects a few users.", "Needs attention in the next few days."],
    "high": ["This is blocking our team.", "Many customers are affected.", "We need this resolved today.", "It is hurting our revenue.", "Our deadline is tomorrow."],
    "urgent": ["URGENT: production is down.", "Critical outage, please respond immediately.", "ASAP, everything is failing.", "Emergency: all users are locked out.", "Down for everyone right now."],
}
N_CUE_TRAIN = 3
N_TPL_TRAIN = 8  # of 10 templates per category; last 2 are test-only


def label(cat, prio, amt):
    needs_human = prio == "urgent" or cat == "cancellation" or (cat == "billing" and amt >= 100)
    return needs_human


def make(split, n, seed):
    rng = random.Random(seed)
    cats = list(CATEGORIES)
    rows = []
    for _ in range(n):
        cat = rng.choice(cats)
        tpls = CATEGORIES[cat]
        tpl = rng.choice(tpls[:N_TPL_TRAIN] if split == "train" else tpls[N_TPL_TRAIN:])
        prio = rng.choice(list(CUES))
        cues = CUES[prio]
        cue = rng.choice(cues[:N_CUE_TRAIN] if split == "train" else cues[N_CUE_TRAIN:])
        product = rng.choice(PRODUCTS)
        amt = rng.choice([9, 19, 29, 49, 79, 99, 120, 250, 480, 900])
        text = tpl.format(product=product, amt=amt, n=rng.randint(2, 30))
        text = f"{text} {cue}" if rng.random() < 0.5 else f"{cue} {text}"
        rows.append({
            "text": text,
            "label": {"category": cat, "priority": prio, "product": product,
                      "needs_human": label(cat, prio, amt if cat == "billing" else 0)},
        })
    return rows


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    write(f"{out}/train.jsonl", make("train", 3000, 1))
    write(f"{out}/test.jsonl", make("test", 500, 2))
    print("wrote train.jsonl (3000) and test.jsonl (500, held-out templates and cues)")
