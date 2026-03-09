from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

def generate_report(results, total_score, filename="data/report.pdf"):
    """
    results: list of dicts with keys {"question", "score"}
    total_score: total marks for the student
    """
    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4

    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "AutoGrader Report")

    c.setFont("Helvetica", 12)
    y = height - 100

    # Loop through questions
    for item in results:
        q = str(item.get("question", ""))
        s = str(item.get("score", ""))

        # Print Q & Score only
        c.drawString(50, y, f"{q}: {s} marks")
        y -= 25

        # Handle page overflow
        if y < 100:
            c.showPage()
            c.setFont("Helvetica", 12)
            y = height - 50

    # Total score at the end
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 80, f"Total Score: {total_score}")

    c.save()
    return filename
