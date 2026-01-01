"""
Automated Data Analysis Report Generator
AI-powered analysis and insights from raw data
Author: Pranay M
"""

import ollama
import json
import csv
import statistics
from datetime import datetime
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn
import sys

console = Console()
MODEL = "llama3.2"
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)


class DataLoader:
    """Load and parse various data formats"""
    
    @staticmethod
    def load_csv(filepath: str) -> tuple:
        """Load CSV file, return headers and data"""
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
            data = list(reader)
        return headers, data
    
    @staticmethod
    def load_json(filepath: str) -> tuple:
        """Load JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        if isinstance(data, list) and data:
            headers = list(data[0].keys()) if isinstance(data[0], dict) else None
            return headers, data
        return None, data
    
    @staticmethod
    def parse_inline(text: str) -> tuple:
        """Parse inline data (CSV format)"""
        lines = text.strip().split('\n')
        if not lines:
            return None, []
        headers = [h.strip() for h in lines[0].split(',')]
        data = []
        for line in lines[1:]:
            values = [v.strip() for v in line.split(',')]
            if len(values) == len(headers):
                data.append(dict(zip(headers, values)))
        return headers, data


class StatisticalAnalyzer:
    """Perform statistical analysis"""
    
    def analyze(self, data: list, headers: list) -> dict:
        """Perform statistical analysis on data"""
        results = {
            "row_count": len(data),
            "column_count": len(headers),
            "columns": {}
        }
        
        for col in headers:
            col_data = [row.get(col) for row in data if row.get(col)]
            results["columns"][col] = self._analyze_column(col_data)
        
        return results
    
    def _analyze_column(self, values: list) -> dict:
        """Analyze a single column"""
        result = {
            "count": len(values),
            "unique": len(set(values)),
            "missing": 0
        }
        
        # Try numeric analysis
        numeric_values = []
        for v in values:
            try:
                numeric_values.append(float(v))
            except (ValueError, TypeError):
                pass
        
        if numeric_values and len(numeric_values) > len(values) * 0.5:
            result["type"] = "numeric"
            result["mean"] = round(statistics.mean(numeric_values), 2)
            result["median"] = round(statistics.median(numeric_values), 2)
            result["min"] = min(numeric_values)
            result["max"] = max(numeric_values)
            if len(numeric_values) > 1:
                result["std_dev"] = round(statistics.stdev(numeric_values), 2)
        else:
            result["type"] = "categorical"
            value_counts = {}
            for v in values:
                value_counts[str(v)] = value_counts.get(str(v), 0) + 1
            result["top_values"] = sorted(value_counts.items(), key=lambda x: -x[1])[:5]
        
        return result


class AIAnalyzer:
    """AI-powered analysis"""
    
    def generate_insights(self, data_sample: list, stats: dict) -> str:
        """Generate AI insights from data"""
        prompt = f"""Analyze this dataset and provide insights:

STATISTICS:
{json.dumps(stats, indent=2, default=str)[:2000]}

DATA SAMPLE (first 10 rows):
{json.dumps(data_sample[:10], indent=2, default=str)[:1500]}

Provide:
1. **Key Findings**: 3-5 main insights from the data
2. **Patterns**: Notable patterns or trends
3. **Anomalies**: Any outliers or unusual values
4. **Correlations**: Potential relationships between columns
5. **Data Quality**: Issues or concerns with the data
6. **Recommendations**: Suggested next steps for analysis

Be specific and data-driven."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']
    
    def answer_question(self, question: str, data_sample: list, stats: dict) -> str:
        """Answer specific questions about the data"""
        prompt = f"""Answer this question about the dataset:

QUESTION: {question}

STATISTICS:
{json.dumps(stats, indent=2, default=str)[:1500]}

DATA SAMPLE:
{json.dumps(data_sample[:15], indent=2, default=str)[:1500]}

Provide a clear, data-supported answer."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']
    
    def suggest_visualizations(self, stats: dict) -> str:
        """Suggest appropriate visualizations"""
        prompt = f"""Based on this dataset structure, suggest appropriate visualizations:

COLUMNS AND TYPES:
{json.dumps({k: v.get('type', 'unknown') for k, v in stats.get('columns', {}).items()}, indent=2)}

STATISTICS:
{json.dumps(stats, indent=2, default=str)[:1500]}

For each suggestion, provide:
1. Chart type
2. Which columns to use
3. What insight it would reveal
4. Implementation notes (e.g., matplotlib, seaborn code snippet)"""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']
    
    def generate_executive_summary(self, stats: dict, insights: str) -> str:
        """Generate executive summary"""
        prompt = f"""Create an executive summary of this data analysis:

STATISTICS:
{json.dumps(stats, indent=2, default=str)[:1000]}

DETAILED INSIGHTS:
{insights[:1500]}

Write a concise executive summary (3-4 paragraphs) that:
1. Summarizes key findings
2. Highlights actionable insights
3. Notes any concerns
4. Recommends next steps

Write for a non-technical audience."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


class ReportGenerator:
    """Generate comprehensive analysis reports"""
    
    def __init__(self):
        self.ai = AIAnalyzer()
    
    def generate_report(self, data: list, headers: list, stats: dict, title: str = "Data Analysis") -> str:
        """Generate full analysis report"""
        
        # Get AI insights
        insights = self.ai.generate_insights(data, stats)
        viz_suggestions = self.ai.suggest_visualizations(stats)
        summary = self.ai.generate_executive_summary(stats, insights)
        
        report = f"""# {title}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary

{summary}

---

## Dataset Overview

- **Total Rows**: {stats['row_count']}
- **Total Columns**: {stats['column_count']}
- **Columns**: {', '.join(headers)}

---

## Column Statistics

"""
        
        for col, col_stats in stats.get('columns', {}).items():
            report += f"### {col}\n"
            report += f"- **Type**: {col_stats.get('type', 'unknown')}\n"
            report += f"- **Count**: {col_stats.get('count', 0)}\n"
            report += f"- **Unique Values**: {col_stats.get('unique', 0)}\n"
            
            if col_stats.get('type') == 'numeric':
                report += f"- **Mean**: {col_stats.get('mean', 'N/A')}\n"
                report += f"- **Median**: {col_stats.get('median', 'N/A')}\n"
                report += f"- **Min**: {col_stats.get('min', 'N/A')}\n"
                report += f"- **Max**: {col_stats.get('max', 'N/A')}\n"
                report += f"- **Std Dev**: {col_stats.get('std_dev', 'N/A')}\n"
            elif col_stats.get('top_values'):
                report += f"- **Top Values**: "
                top = [f"{v[0]} ({v[1]})" for v in col_stats['top_values'][:3]]
                report += ", ".join(top) + "\n"
            report += "\n"
        
        report += f"""---

## AI-Generated Insights

{insights}

---

## Visualization Recommendations

{viz_suggestions}

---

## Appendix: Data Sample

First 5 rows of data:

| {' | '.join(headers)} |
| {' | '.join(['---'] * len(headers))} |
"""
        for row in data[:5]:
            values = [str(row.get(h, ''))[:20] for h in headers]
            report += f"| {' | '.join(values)} |\n"
        
        return report


# ============= CLI Interface =============

def show_banner():
    banner = """
╔══════════════════════════════════════════════════════════════╗
║          📊 Data Analysis Report Generator 📊                 ║
║              AI-Powered Data Insights                         ║
║                   Author: Pranay M                            ║
╚══════════════════════════════════════════════════════════════╝
    """
    console.print(Panel(banner, style="bold cyan"))


def show_menu():
    table = Table(title="Analysis Tools", show_header=False, box=None)
    table.add_column("Option", style="cyan")
    table.add_column("Description")
    
    table.add_row("1", "📄 Analyze CSV File")
    table.add_row("2", "📋 Analyze JSON File")
    table.add_row("3", "✏️  Analyze Inline Data")
    table.add_row("4", "❓ Ask Questions About Data")
    table.add_row("5", "📈 Get Visualization Suggestions")
    table.add_row("6", "📑 Generate Full Report")
    table.add_row("0", "🚪 Exit")
    
    console.print(table)


# Global state to hold current data
current_data = {"headers": None, "data": None, "stats": None}


def analyze_csv():
    """Analyze a CSV file"""
    filepath = Prompt.ask("CSV file path")
    
    if not Path(filepath).exists():
        console.print("[red]File not found[/red]")
        return
    
    with Progress(SpinnerColumn(), TextColumn("Loading and analyzing...")) as progress:
        task = progress.add_task("", total=None)
        
        headers, data = DataLoader.load_csv(filepath)
        analyzer = StatisticalAnalyzer()
        stats = analyzer.analyze(data, headers)
        
        current_data["headers"] = headers
        current_data["data"] = data
        current_data["stats"] = stats
    
    # Display summary
    table = Table(title="Dataset Overview")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Rows", str(stats['row_count']))
    table.add_row("Columns", str(stats['column_count']))
    
    console.print(table)
    
    # Column overview
    col_table = Table(title="Column Summary")
    col_table.add_column("Column", style="cyan")
    col_table.add_column("Type")
    col_table.add_column("Unique")
    col_table.add_column("Sample Stats")
    
    for col, col_stats in stats['columns'].items():
        sample = ""
        if col_stats['type'] == 'numeric':
            sample = f"mean={col_stats.get('mean', 'N/A')}"
        else:
            top = col_stats.get('top_values', [])
            if top:
                sample = f"top: {top[0][0]}"
        
        col_table.add_row(
            col[:20],
            col_stats['type'],
            str(col_stats['unique']),
            sample
        )
    
    console.print(col_table)
    
    if Confirm.ask("\nGenerate AI insights?"):
        ai = AIAnalyzer()
        with Progress(SpinnerColumn(), TextColumn("Generating insights...")) as progress:
            task = progress.add_task("", total=None)
            insights = ai.generate_insights(data, stats)
        console.print(Panel(insights, title="AI Insights"))


def analyze_json():
    """Analyze a JSON file"""
    filepath = Prompt.ask("JSON file path")
    
    if not Path(filepath).exists():
        console.print("[red]File not found[/red]")
        return
    
    with Progress(SpinnerColumn(), TextColumn("Loading...")) as progress:
        task = progress.add_task("", total=None)
        
        headers, data = DataLoader.load_json(filepath)
        
        if not headers or not isinstance(data, list):
            console.print("[yellow]JSON structure not suitable for tabular analysis[/yellow]")
            console.print(f"Data type: {type(data)}")
            return
        
        analyzer = StatisticalAnalyzer()
        stats = analyzer.analyze(data, headers)
        
        current_data["headers"] = headers
        current_data["data"] = data
        current_data["stats"] = stats
    
    console.print(f"[green]Loaded {stats['row_count']} records with {stats['column_count']} fields[/green]")


def analyze_inline():
    """Analyze inline pasted data"""
    console.print("[cyan]Paste your CSV data (header row first, then data rows):[/cyan]")
    console.print("[dim]Press Enter twice when done[/dim]")
    
    lines = []
    empty_count = 0
    while True:
        try:
            line = input()
            if line == "":
                empty_count += 1
                if empty_count >= 2:
                    break
            else:
                empty_count = 0
            lines.append(line)
        except EOFError:
            break
    
    text = "\n".join(lines)
    headers, data = DataLoader.parse_inline(text)
    
    if not headers or not data:
        console.print("[red]Could not parse data[/red]")
        return
    
    analyzer = StatisticalAnalyzer()
    stats = analyzer.analyze(data, headers)
    
    current_data["headers"] = headers
    current_data["data"] = data
    current_data["stats"] = stats
    
    console.print(f"[green]Parsed {len(data)} rows with {len(headers)} columns[/green]")


def ask_questions():
    """Ask questions about loaded data"""
    if not current_data["data"]:
        console.print("[yellow]Load data first[/yellow]")
        return
    
    ai = AIAnalyzer()
    
    while True:
        question = Prompt.ask("\nAsk a question (or 'done')")
        if question.lower() == 'done':
            break
        
        with Progress(SpinnerColumn(), TextColumn("Thinking...")) as progress:
            task = progress.add_task("", total=None)
            answer = ai.answer_question(question, current_data["data"], current_data["stats"])
        
        console.print(Panel(answer, title="Answer"))


def viz_suggestions():
    """Get visualization suggestions"""
    if not current_data["stats"]:
        console.print("[yellow]Load data first[/yellow]")
        return
    
    ai = AIAnalyzer()
    
    with Progress(SpinnerColumn(), TextColumn("Generating suggestions...")) as progress:
        task = progress.add_task("", total=None)
        suggestions = ai.suggest_visualizations(current_data["stats"])
    
    console.print(Panel(suggestions, title="Visualization Suggestions"))


def generate_full_report():
    """Generate comprehensive report"""
    if not current_data["data"]:
        console.print("[yellow]Load data first[/yellow]")
        return
    
    title = Prompt.ask("Report title", default="Data Analysis Report")
    
    generator = ReportGenerator()
    
    with Progress(SpinnerColumn(), TextColumn("Generating report...")) as progress:
        task = progress.add_task("", total=None)
        report = generator.generate_report(
            current_data["data"],
            current_data["headers"],
            current_data["stats"],
            title
        )
    
    # Save report
    filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    filepath = REPORTS_DIR / filename
    filepath.write_text(report)
    
    console.print(f"[green]Report saved to {filepath}[/green]")
    
    if Confirm.ask("Display report?"):
        console.print(Panel(report[:3000] + "\n..." if len(report) > 3000 else report))


def main():
    show_banner()
    
    try:
        ollama.list()
    except Exception:
        console.print("[red]Error: Ollama not running. Start with: ollama serve[/red]")
        sys.exit(1)
    
    while True:
        show_menu()
        choice = Prompt.ask("\nSelect option", default="0")
        
        if choice == "0":
            console.print("[yellow]Goodbye![/yellow]")
            break
        elif choice == "1":
            analyze_csv()
        elif choice == "2":
            analyze_json()
        elif choice == "3":
            analyze_inline()
        elif choice == "4":
            ask_questions()
        elif choice == "5":
            viz_suggestions()
        elif choice == "6":
            generate_full_report()
        else:
            console.print("[red]Invalid option[/red]")
        
        console.print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
