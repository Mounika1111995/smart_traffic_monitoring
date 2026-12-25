"""
Traffic Analytics PDF Report Generator
Generates publication-quality downloadable PDF reports using actual database records and ReportLab.
"""
import os
from datetime import datetime
from typing import Dict, Any, List
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from config.settings import EXPORTS_DIR

class TrafficPDFReportGenerator:
    def __init__(self, output_dir: str = str(EXPORTS_DIR)):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_report(
        self,
        summary_metrics: Dict[str, Any],
        hourly_data: List[Dict[str, Any]],
        violations_data: List[Dict[str, Any]],
        ai_summary: str,
        location_name: str = "Main Street Intersection",
        speed_limit: float = 50.0
    ) -> str:
        """
        Build and save comprehensive PDF traffic report.
        Returns the absolute path of the generated PDF.
        """
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"Traffic_Report_{timestamp_str}.pdf"
        filepath = os.path.join(self.output_dir, filename)

        doc = SimpleDocTemplate(
            filepath,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()
        # Custom styles
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=22,
            leading=26,
            textColor=colors.HexColor('#0f172a'),
            spaceAfter=6
        )
        subtitle_style = ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#64748b'),
            spaceAfter=15
        )
        h2_style = ParagraphStyle(
            'H2',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=13,
            leading=17,
            textColor=colors.HexColor('#1e293b'),
            spaceBefore=12,
            spaceAfter=6
        )
        body_style = ParagraphStyle(
            'Body',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor('#334155'),
            spaceAfter=8
        )
        callout_style = ParagraphStyle(
            'Callout',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor('#1e293b'),
            spaceAfter=8
        )

        elements = []

        # 1. Header Banner
        elements.append(Paragraph("🚦 AI Intelligent Traffic Monitoring System", title_style))
        report_date = datetime.now().strftime("%B %d, %Y - %H:%M:%S")
        elements.append(Paragraph(f"Location: <b>{location_name}</b> | Generated: {report_date}", subtitle_style))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563eb'), spaceAfter=14))

        # 2. Executive AI Analysis Summary
        elements.append(Paragraph("Executive Summary & AI Traffic Assessment", h2_style))
        formatted_summary = ai_summary.replace("\n", "<br/>")
        elements.append(Paragraph(formatted_summary, body_style))
        elements.append(Spacer(1, 10))

        # 3. Core KPI Table
        elements.append(Paragraph("Traffic Analytics Key Performance Indicators", h2_style))
        kpi_data = [
            ["Metric Parameter", "Observed Value", "Configured Baseline / Notes"],
            ["Total Vehicles Detected", str(summary_metrics.get("total_vehicles", 0)), "Cumulative Unique Track IDs"],
            ["Recognized Registration Plates", str(summary_metrics.get("plates_recognized", 0)), "Extracted via OCR with Preprocessing"],
            ["Average Calibrated Speed", f"{summary_metrics.get('average_speed', 0.0)} km/h", "Perspective Homography Transformation"],
            ["Maximum Recorded Speed", f"{summary_metrics.get('max_speed', 0.0)} km/h", "Peak Velocity Recorded in Zone"],
            ["Active Speed Limit", f"{speed_limit} km/h", "Enforcement Threshold"],
            ["Speed Violations Detected", str(summary_metrics.get("violations", 0)), f"Exceeded {speed_limit} km/h Limit"]
        ]
        kpi_table = Table(kpi_data, colWidths=[200, 120, 220])
        kpi_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e293b')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9.5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f8fafc'), colors.white]),
        ]))
        elements.append(kpi_table)
        elements.append(Spacer(1, 14))

        # 4. Vehicle Classifications Breakdown Table
        elements.append(Paragraph("Vehicle Classification Distribution", h2_style))
        cat_counts = summary_metrics.get("category_counts", {})
        total_veh = max(1, summary_metrics.get("total_vehicles", 1))

        cat_data = [["Vehicle Category", "Count", "Traffic Share (%)"]]
        for cat in ["Car", "Motorcycle", "Bus", "Truck", "Auto-rickshaw", "Van", "Bicycle"]:
            cnt = cat_counts.get(cat, 0)
            pct = (cnt / total_veh) * 100.0
            cat_data.append([cat, str(cnt), f"{pct:.1f}%"])

        cat_table = Table(cat_data, colWidths=[200, 140, 200])
        cat_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#334155')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f8fafc'), colors.white]),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(cat_table)
        elements.append(Spacer(1, 14))

        # 5. Directional Flow
        elements.append(Paragraph("Directional Flow Analysis", h2_style))
        dir_counts = summary_metrics.get("direction_counts", {})
        dir_data = [
            ["Direction", "Count", "Proportion"],
            ["Incoming (Toward Camera)", str(dir_counts.get("INCOMING", 0)), f"{(dir_counts.get('INCOMING', 0)/total_veh)*100:.1f}%"],
            ["Outgoing (Away From Camera)", str(dir_counts.get("OUTGOING", 0)), f"{(dir_counts.get('OUTGOING', 0)/total_veh)*100:.1f}%"]
        ]
        dir_table = Table(dir_data, colWidths=[200, 140, 200])
        dir_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#475569')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f8fafc'), colors.white]),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(dir_table)
        elements.append(Spacer(1, 14))

        # 6. Speed Violations Summary
        if violations_data:
            elements.append(Paragraph(f"Recent Speed Limit Violations (Threshold: {speed_limit} km/h)", h2_style))
            viol_rows = [["ID", "Category", "Plate Number", "Speed", "Timestamp"]]
            for v in violations_data[:8]:
                viol_rows.append([
                    f"#{v.get('vehicle_id')}",
                    str(v.get('category')),
                    str(v.get('plate_number') or "UNCLEAR"),
                    f"{v.get('speed_kmh', 0.0):.1f} km/h",
                    str(v.get('timestamp'))[-8:]
                ])
            viol_table = Table(viol_rows, colWidths=[60, 120, 150, 90, 120])
            viol_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#b91c1c')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#fca5a5')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#fef2f2'), colors.white]),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(viol_table)
            elements.append(Spacer(1, 14))

        # 7. Calibration Requirements & Disclaimers
        elements.append(Paragraph("System Calibration & Engineering Limitations", h2_style))
        disclaimer_text = (
            "Speed estimation is derived via a 4-point projective homography mapping the camera image plane to a calibrated "
            "metric road rectangle (12m x 30m). All vehicle speeds represent bottom-center road contact trajectories smoothed "
            "over a multi-frame moving average. Speeds outside the calibrated region are disregarded to prevent non-linear "
            "optical distortion error. OCR license plates are localized through morphological gradient analysis and verified "
            "against confidence thresholds."
        )
        elements.append(Paragraph(disclaimer_text, callout_style))

        # Build PDF
        doc.build(elements)
        return filepath

