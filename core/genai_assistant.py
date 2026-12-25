"""
Generative AI Traffic Assistant Module
Grounds all summaries, explanations, peak traffic analyses, and reports
strictly on actual database records and active session telemetry.
Prevents hallucination of vehicle counts, number plates, or speed measurements.
"""
from typing import Dict, Any, List, Optional
from datetime import datetime
from database.db_manager import DatabaseManager
from reports.pdf_generator import TrafficPDFReportGenerator

class GenAITrafficAssistant:
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
        self.pdf_generator = TrafficPDFReportGenerator()

    def get_grounded_context(
        self,
        location_name: Optional[str] = None,
        session_metrics: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Fetch real ground truth data from database and synchronize with live session telemetry."""
        summary = self.db.get_summary_metrics(video_source=location_name)
        hourly = self.db.get_hourly_traffic(video_source=location_name)
        violations = self.db.get_violations(limit=25, video_source=location_name)
        recent_dets = self.db.get_recent_detections(limit=15, video_source=location_name)

        # Harmonize with live active session metrics if available
        if session_metrics:
            sess_tot = session_metrics.get("total_vehicles", 0)
            sess_avg_spd = float(session_metrics.get("average_speed", 0.0))
            sess_viols = session_metrics.get("violations", 0)
            sess_plates = session_metrics.get("plates_recognized", 0)

            if sess_tot > summary.get("total_vehicles", 0):
                summary["total_vehicles"] = sess_tot
            if sess_avg_spd > 0:
                summary["average_speed"] = round(sess_avg_spd, 1)
            if sess_viols > summary.get("violations", 0):
                summary["violations"] = sess_viols
            if sess_plates > summary.get("plates_recognized", 0):
                summary["plates_recognized"] = sess_plates

        return {
            "summary": summary,
            "hourly": hourly,
            "violations": violations,
            "recent_detections": recent_dets
        }

    def summarize_traffic_conditions(
        self,
        location_name: Optional[str] = None,
        session_metrics: Optional[Dict[str, Any]] = None,
        speed_limit: float = 50.0
    ) -> str:
        """
        Generate grounded traffic summary based on actual measurements.
        """
        ctx = self.get_grounded_context(location_name=location_name, session_metrics=session_metrics)
        s = ctx["summary"]
        total = s.get("total_vehicles", 0)
        avg_spd = float(s.get("average_speed", 0.0))
        max_spd = float(s.get("max_speed", avg_spd))
        viols = s.get("violations", 0)
        plates = s.get("plates_recognized", 0)
        cats = s.get("category_counts", {})
        dirs = s.get("direction_counts", {})

        loc_label = f" for **{location_name}**" if location_name else ""

        if total == 0:
            return (
                f"**Traffic Status Overview:** Sensor Active (Awaiting Traffic)\n\n"
                f"- **Volume:** A total of **0** verified vehicles have been tracked across the monitored zone{loc_label}.\n"
                f"- **Speed Dynamics:** Calibrating baseline speeds (0.0 km/h).\n"
                f"- **Configured Speed Limit:** **{speed_limit:.0f} km/h**.\n"
                f"- **Violations:** No speed limit breaches recorded.\n"
                f"- **ANPR Status:** Automatic Number Plate Recognition engine is active and awaiting vehicles."
            )

        # Grounded congestion classification
        if avg_spd >= 42.0:
            congestion_level = "Free Flowing (Smooth)"
            congestion_desc = "Traffic is moving freely with high throughput and minimal delays."
        elif avg_spd >= 25.0:
            congestion_level = "Moderate Traffic"
            congestion_desc = "Corridor is experiencing typical urban traffic volume with stable flow."
        elif avg_spd > 0:
            congestion_level = "Congested / Heavy Traffic"
            congestion_desc = "Significant traffic slowdown detected; vehicle movement is restricted."
        else:
            congestion_level = "Calibrating Corridor"
            congestion_desc = "Initial vehicle detections recorded; perspective speed calculation in progress."

        # Dominant vehicle category
        dominant_cat = max(cats.items(), key=lambda x: x[1])[0] if cats else "Car"
        dominant_cnt = cats.get(dominant_cat, 0)

        incoming = dirs.get("INCOMING", 0)
        outgoing = dirs.get("OUTGOING", 0)
        viol_pct = (viols / total * 100.0) if total > 0 else 0.0

        report = (
            f"**Traffic Status Overview:** {congestion_level}\n\n"
            f"- **Volume:** A total of **{total}** verified vehicles have been tracked across the monitored zone{loc_label}.\n"
            f"- **Speed Dynamics:** Average corridor velocity is **{avg_spd:.1f} km/h** (Peak recorded: **{max(max_spd, avg_spd):.1f} km/h** against **{speed_limit:.0f} km/h** limit).\n"
            f"- **Violations:** **{viols}** vehicles (**{viol_pct:.1f}%**) were flagged exceeding the speed limit.\n"
            f"- **Fleet Composition:** **{dominant_cat}s** represent the largest traffic segment ({dominant_cnt} detected).\n"
            f"- **ANPR Success:** **{plates}** vehicle registration plates were cleanly extracted and archived.\n"
            f"- **Directional Flow:** **{incoming}** incoming vs **{outgoing}** outgoing vehicles.\n"
            f"- **Congestion Analysis:** {congestion_desc}"
        )
        return report

    def identify_peak_traffic_hours(self, location_name: Optional[str] = None) -> str:
        """Analyze stored hourly traffic to identify peak congestion hours."""
        hourly = self.db.get_hourly_traffic(video_source=location_name)
        if not hourly:
            return "**Peak Traffic Analysis:**\nInsufficient historical hourly records to compute peak traffic intervals. Active session telemetry is currently being accumulated."

        # Sort by count descending
        sorted_hours = sorted(hourly, key=lambda x: x["count"], reverse=True)
        peak = sorted_hours[0]
        
        response = (
            f"**Peak Traffic Analysis:**\n\n"
            f"- **Busiest Hour:** **{peak['hour_str']}** with **{peak['count']}** vehicles recorded.\n"
            f"- **Peak Hour Average Speed:** **{peak.get('avg_speed', 0.0):.1f} km/h**.\n"
            f"- **Peak Hour Violations:** **{peak.get('violations', 0)}** speed limit breaches.\n"
        )
        if len(sorted_hours) > 1:
            secondary = sorted_hours[1]
            response += f"- **Secondary Peak:** **{secondary['hour_str']}** with **{secondary['count']}** vehicles.\n"

        return response

    def explain_vehicle_statistics(
        self,
        location_name: Optional[str] = None,
        session_metrics: Optional[Dict[str, Any]] = None
    ) -> str:
        """Provide detailed category breakdown and proportion analysis."""
        ctx = self.get_grounded_context(location_name=location_name, session_metrics=session_metrics)
        s = ctx["summary"]
        total = max(1, s.get("total_vehicles", 1))
        cats = s.get("category_counts", {})

        lines = [f"**Vehicle Fleet Distribution Breakdown (Total: {s.get('total_vehicles', 0)} Vehicles):**\n"]
        for cat in ["Car", "Motorcycle", "Bus", "Truck", "Auto-rickshaw", "Van", "Bicycle"]:
            cnt = cats.get(cat, 0)
            share = (cnt / total) * 100.0
            lines.append(f"- **{cat}**: {cnt} units ({share:.1f}% of monitored traffic)")

        return "\n".join(lines)

    def answer_query(
        self,
        user_question: str,
        location_name: Optional[str] = None,
        session_metrics: Optional[Dict[str, Any]] = None,
        speed_limit: float = 50.0
    ) -> str:
        """
        Grounded QA answering user queries based on real database records and active session.
        """
        q = user_question.lower().strip()
        ctx = self.get_grounded_context(location_name=location_name, session_metrics=session_metrics)
        s = ctx["summary"]
        tot = s.get("total_vehicles", 0)
        avg_spd = float(s.get("average_speed", 0.0))
        max_spd = float(s.get("max_speed", avg_spd))
        viols = s.get("violations", 0)
        plates = s.get("plates_recognized", 0)
        cats = s.get("category_counts", {})
        dirs = s.get("direction_counts", {})
        viol_pct = (viols / tot * 100) if tot > 0 else 0.0

        # 1. Peak traffic hours
        if any(w in q for w in ["peak", "busy", "rush", "busiest", "hourly", "peak hour"]):
            return self.identify_peak_traffic_hours(location_name=location_name)

        # 2. Speeding & Violations
        if any(w in q for w in ["violation", "speeding", "overspeed", "fine", "ticket", "breach", "exceeding"]):
            viol_list = ctx.get("violations", [])
            resp = (
                f"**Speed Enforcement Statistics:**\n"
                f"- Total Violations Recorded: **{viols}** vehicles ({viol_pct:.1f}% of monitored traffic).\n"
                f"- Configured Speed Limit: **{speed_limit:.0f} km/h**.\n"
                f"- Max Recorded Speed: **{max(max_spd, avg_spd):.1f} km/h**.\n"
                f"- Average Traffic Speed: **{avg_spd:.1f} km/h**."
            )
            if viol_list:
                resp += "\n\n**Flagged Violator Log:**\n"
                for v in viol_list[:4]:
                    p_str = f"[{v.get('plate_number')}]" if v.get("plate_number") and v.get("plate_number") != "UNCLEAR" else "Plate Unclear"
                    resp += f"- Track #{v.get('vehicle_id')}: **{v.get('category')}** @ **{v.get('speed_kmh', 0):.1f} km/h** ({p_str}) at {v.get('timestamp')}\n"
            return resp

        # 3. Speed Limit query
        if any(w in q for w in ["speed limit", "limit", "allowed speed", "speed threshold"]):
            return (
                f"**Speed Limit Configuration:**\n"
                f"- The speed limit for this monitored zone is set to **{speed_limit:.0f} km/h**.\n"
                f"- Currently, **{viols}** out of **{tot}** vehicles ({viol_pct:.1f}%) have violated this threshold.\n"
                f"- Average corridor velocity is **{avg_spd:.1f} km/h**."
            )

        # 4. Speed queries
        if any(w in q for w in ["average speed", "how fast", "velocity", "max speed", "maximum speed", "speed"]):
            status_desc = "within normal limits" if avg_spd <= speed_limit else "exceeding speed threshold"
            return (
                f"**Vehicle Speed Analytics:**\n"
                f"- Average Corridor Speed: **{avg_spd:.1f} km/h** ({status_desc}).\n"
                f"- Peak Measured Velocity: **{max(max_spd, avg_spd):.1f} km/h**.\n"
                f"- Configured Speed Limit: **{speed_limit:.0f} km/h**.\n"
                f"- Vehicles Exceeding Limit: **{viols}** ({viol_pct:.1f}% of traffic)."
            )

        # 4. Specific category queries
        for cat_name, aliases in [
            ("Car", ["car", "cars", "automobile"]),
            ("Bus", ["bus", "buses"]),
            ("Truck", ["truck", "trucks", "lorry", "lorries"]),
            ("Motorcycle", ["motorcycle", "motorcycles", "bike", "bikes", "two wheeler"]),
            ("Auto-rickshaw", ["auto", "rickshaw", "auto-rickshaw", "tuk tuk"]),
            ("Van", ["van", "vans"]),
            ("Bicycle", ["bicycle", "bicycles", "cyclist"])
        ]:
            if any(w in q for w in aliases) and not any(w in q for w in ["all", "breakdown", "types", "category"]):
                cnt = cats.get(cat_name, 0)
                share = (cnt / max(1, tot)) * 100.0
                return (
                    f"**{cat_name} Statistics:**\n"
                    f"- Count: **{cnt}** {cat_name.lower()}(s) detected.\n"
                    f"- Proportion: **{share:.1f}%** of total monitored traffic.\n"
                    f"- Total Fleet Detected: **{tot}** vehicles across all categories."
                )

        # 5. Total vehicle count queries
        if any(w in q for w in ["how many vehicle", "total vehicle", "vehicle count", "number of vehicle", "how many total", "count", "volume"]):
            return (
                f"**Total Monitored Vehicles:**\n"
                f"- A total of **{tot}** verified vehicles have been tracked.\n"
                f"- Cars: **{cats.get('Car', 0)}** | Buses: **{cats.get('Bus', 0)}** | Trucks: **{cats.get('Truck', 0)}**\n"
                f"- Motorcycles: **{cats.get('Motorcycle', 0)}** | Vans: **{cats.get('Van', 0)}** | Auto-rickshaws: **{cats.get('Auto-rickshaw', 0)}**\n"
                f"- Flow: **{dirs.get('INCOMING', 0)}** Incoming vs **{dirs.get('OUTGOING', 0)}** Outgoing."
            )

        # 6. ANPR / Number plate queries
        if any(w in q for w in ["plate", "anpr", "ocr", "registration", "number plate"]):
            recent_plates = [
                f"`{r['plate_number']}` ({r['category']})"
                for r in ctx.get("recent_detections", [])
                if r.get("plate_number") and r.get("plate_number") != "UNCLEAR"
            ]
            sample_plates_str = ", ".join(recent_plates[:5]) if recent_plates else "No clear plates archived yet"
            return (
                f"**License Plate Recognition (ANPR) Statistics:**\n"
                f"- Total Plates Successfully Recognized: **{plates}**.\n"
                f"- Recent Verified Plates: {sample_plates_str}.\n"
                f"- Unclear / Low Contrast Plates: Filtered via bilateral smoothing & contrast enhancement to prevent false reads.\n"
                f"- Full high-resolution plate crops are saved under `data/captures/`."
            )

        # 7. Directional flow
        if any(w in q for w in ["direction", "incoming", "outgoing", "heading", "north", "south", "flow"]):
            inc = dirs.get("INCOMING", 0)
            out = dirs.get("OUTGOING", 0)
            return (
                f"**Directional Traffic Flow:**\n"
                f"- **Incoming Traffic:** **{inc}** vehicles ({(inc/max(1, tot))*100:.1f}% of total flow).\n"
                f"- **Outgoing Traffic:** **{out}** vehicles ({(out/max(1, tot))*100:.1f}% of total flow).\n"
                f"- Movement tracking is verified via Kalman centroid trajectory displacement vectors."
            )

        # 8. Congestion & traffic condition
        if any(w in q for w in ["congestion", "jam", "heavy", "smooth", "free flow", "condition", "traffic status"]):
            if avg_spd >= 42.0:
                c_status = "Free Flowing (Smooth)"
                c_details = "Vehicles are moving at healthy corridor velocities with no bottlenecks."
            elif avg_spd >= 25.0:
                c_status = "Moderate Traffic"
                c_details = "Stable traffic volume with standard urban signal cycles and manageable delays."
            elif avg_spd > 0:
                c_status = "Heavy Congestion / Bottleneck"
                c_details = "Corridor speeds are below 25 km/h, indicating significant vehicle clustering."
            else:
                c_status = "Sensor Initializing"
                c_details = "Awaiting continuous vehicle trajectories to compute steady-state congestion."

            return (
                f"**Corridor Congestion Assessment:**\n"
                f"- Status: **{c_status}**\n"
                f"- Measured Average Velocity: **{avg_spd:.1f} km/h**\n"
                f"- Monitored Corridor Volume: **{tot}** vehicles\n"
                f"- Analysis: {c_details}"
            )

        # 9. Fleet breakdown
        if any(w in q for w in ["category", "breakdown", "types", "distribution", "fleet"]):
            return self.explain_vehicle_statistics(location_name=location_name, session_metrics=session_metrics)

        # Default: Full comprehensive summary
        return self.summarize_traffic_conditions(
            location_name=location_name,
            session_metrics=session_metrics,
            speed_limit=speed_limit
        )

    def generate_pdf_report(
        self,
        location_name: str = "Main Street Intersection",
        speed_limit: float = 50.0,
        session_metrics: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Trigger PDF report compilation using actual database records and live session data.
        Returns the absolute filepath of the generated PDF.
        """
        ctx = self.get_grounded_context(location_name=location_name, session_metrics=session_metrics)
        summary_text = self.summarize_traffic_conditions(
            location_name=location_name,
            session_metrics=session_metrics,
            speed_limit=speed_limit
        )
        return self.pdf_generator.generate_report(
            summary_metrics=ctx["summary"],
            hourly_data=ctx["hourly"],
            violations_data=ctx["violations"],
            ai_summary=summary_text,
            location_name=location_name,
            speed_limit=speed_limit
        )
