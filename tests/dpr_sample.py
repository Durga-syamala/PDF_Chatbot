"""Generates a realistic ~20 page DPR (detailed project report) PDF for tests. Facts live in FACTS so
tests can check extracted answers against what was written, never against hardcoded app output."""
from __future__ import annotations
import pymupdf

FACTS = {
    "entrepreneur": "Mr. Ramesh Kumar Patil",
    "project": "Patil Agro Foods Processing Unit",
    "district": "Nashik",
    "village": "Kanakpur",
    "taluk": "Sinnar",
    "direct_emp": "25",
    "indirect_emp": "40",
    "cost": "1,85,00,000",
    "machinery": "62,50,000",
    "capacity": "1200 metric tonnes per annum",
    "working_capital": "18,00,000",
    "revenue": "3,40,00,000",
}

PARAS = {
    1: ["DETAILED PROJECT REPORT", f"Name of the Project: {FACTS['project']}", f"Name of the Entrepreneur: {FACTS['entrepreneur']}",
        "Prepared for submission to the District Industries Centre."],
    2: ["1. Promoter Profile",
        f"The promoter of the unit is {FACTS['entrepreneur']}, a graduate in agriculture with eight years of experience in food processing.",
        "The unit will be set up as a proprietorship concern."],
    3: ["2. Project Location",
        f"The unit will be located at Plot No. 45, MIDC Industrial Area, Village {FACTS['village']}, Taluk {FACTS['taluk']}, "
        f"District {FACTS['district']}, Maharashtra 422103.",
        "The site has road access and is close to the market yard."],
    4: ["3. Land and Building",
        "The land requirement is 2500 square metres of industrial plot which is already owned by the promoter.",
        "The building requirement is a factory shed of 800 square metres and an office of 60 square metres."],
    5: ["4. Production",
        f"The installed production capacity of the unit is {FACTS['capacity']}.",
        "The unit will produce dehydrated onion flakes and powder in two shifts."],
    6: ["5. Raw Materials",
        "The main raw material is fresh red onion procured from local farmers within thirty kilometres.",
        "Packing material includes polythene bags and corrugated boxes."],
    7: ["6. Utilities",
        "The connected electricity requirement is 75 kW from the state electricity board.",
        "The water requirement is 12000 litres per day, met from a bore well."],
    8: ["7. Employment",
        f"The project will give direct employment to {FACTS['direct_emp']} persons and indirect employment to {FACTS['indirect_emp']} persons.",
        "Skilled workers will be recruited locally."],
    9: ["8. Implementation Schedule",
        "The project will be implemented in 9 months from the date of loan sanction.",
        "Civil work will take four months and machinery installation three months."],
    10: ["9. Profitability",
         "The unit is expected to achieve a net profit margin of 14 percent in the third year of operation.",
         "The debt service coverage ratio is 2.1 and the break-even point is 48 percent of capacity."],
}

TABLES = {
    11: ("10. Project Cost", [["Item", "Amount (Rs.)"], ["Land and site development", "12,00,000"],
                              ["Building and civil work", "38,50,000"], ["Plant and machinery", FACTS["machinery"]],
                              ["Working capital margin", FACTS["working_capital"]], ["Total Project Cost", FACTS["cost"]]]),
    12: ("11. Machinery Cost", [["Machine", "Qty", "Cost (Rs.)"], ["Onion slicer", "2", "8,00,000"],
                                ["Tray dryer", "4", "30,00,000"], ["Grinder", "2", "9,50,000"],
                                ["Total machinery cost", "", FACTS["machinery"]]]),
    13: ("12. Means of Finance", [["Source", "Amount (Rs.)", "Percent"], ["Promoter contribution", "37,00,000", "20"],
                                  ["Term loan from bank", "1,48,00,000", "80"], ["Total", FACTS["cost"], "100"]]),
    14: ("13. Working Capital", [["Particulars", "Amount (Rs.)"], ["Raw material stock", "9,00,000"],
                                 ["Finished goods", "6,00,000"], ["Total working capital requirement", FACTS["working_capital"]]]),
    15: ("14. Projected Revenue", [["Year", "Sales (Rs.)"], ["Year 1", "2,00,00,000"], ["Year 2", "2,80,00,000"],
                                   ["Year 3", FACTS["revenue"]]]),
}


def build_dpr(path, extra_pages: int = 5) -> bytes:
    doc = pymupdf.open()
    for n in range(1, 16):
        pg = doc.new_page(width=595, height=842)
        if n in PARAS:
            y = 90
            for k, line in enumerate(PARAS[n]):
                tb = pymupdf.Rect(60, y, 535, y + 120)
                pg.insert_textbox(tb, line, fontsize=15 if k == 0 else 11)
                y += 30 if k == 0 else 60
        else:
            title, rows = TABLES[n]
            pg.insert_text((60, 80), title, fontsize=15)
            x0, y0, rh = 60, 110, 26
            cw = 470 / len(rows[0])
            for r, row in enumerate(rows):
                for c, txt in enumerate(row):
                    rect = pymupdf.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
                    pg.draw_rect(rect, color=0, width=1)
                    pg.insert_text((rect.x0 + 4, rect.y1 - 8), txt, fontsize=10)
    for i in range(extra_pages):
        pg = doc.new_page(width=595, height=842)
        pg.insert_textbox(pymupdf.Rect(60, 90, 535, 700),
                          f"Annexure {i + 1}. General notes. The unit will follow all statutory norms and safety rules. " * 4,
                          fontsize=11)
    doc.save(path)
    doc.close()
    return open(path, "rb").read()
