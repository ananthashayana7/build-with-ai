"""Make the made-up handbook PDF used in the video demo."""
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

PAGES = [
    ("Welcome to Lumen Leaf Software", [
        "This handbook explains how we work at Lumen Leaf Software, a made-up company used for this demo. "
        "It covers working hours, leave, equipment, travel and learning.",
        "If something here is unclear, ask the People team on the internal help desk.",
    ]),
    ("Working hours", [
        "Our core hours are 11 AM to 4 PM India time. Outside core hours you can plan your day freely.",
        "Teams agree on one no-meeting day each week. Most teams pick Wednesday.",
        "Remote work: you can work from home up to three days a week. Fully remote arrangements need your manager's approval.",
    ]),
    ("Leave policy", [
        "Every employee gets 24 days of paid annual leave each calendar year, added at 2 days per month.",
        "Carry forward: you can carry forward up to 10 unused days into the next year. Days above 10 lapse on 31 December.",
        "Sick leave is separate: 8 days a year. A doctor's note is needed for sick leave longer than 2 days in a row.",
        "Apply for planned leave at least one week ahead in the HR portal.",
    ]),
    ("Equipment", [
        "New joiners receive a laptop on day one. Laptops are replaced every 3 years.",
        "You can claim up to Rs 15,000 once every two years for a desk, chair or monitor for your home office. Keep the bills.",
    ]),
    ("Travel and expenses", [
        "Book work travel through the travel desk at least 10 days ahead when you can.",
        "Daily food allowance on work trips is Rs 1,200 within India.",
        "Submit expense claims within 30 days of the trip, with receipts.",
    ]),
    ("Learning budget", [
        "Each employee has a learning budget of Rs 40,000 per year for courses, books and conferences.",
        "Unused learning budget does not carry forward.",
        "Share one thing you learned with your team after any paid course.",
    ]),
]


def main(out):
    styles = getSampleStyleSheet()
    story = []
    for i, (title, paras) in enumerate(PAGES):
        story.append(Paragraph(title, styles["Heading1"]))
        for p in paras:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 8))
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(out, pagesize=A4).build(story)


if __name__ == "__main__":
    main(sys.argv[1])
