"""
Bug Injection Module
=====================
Provides various bug injection mechanisms for data analysis.

Bug Types:
A) Data-Level Errors: Missing values, outliers, schema mismatch, label noise
B) Code-Level Errors: Wrong column name, off-by-one bug, silent logic error
C) Reasoning Errors: Ambiguous instructions, contradictory goals, missing constraints
D) Tool Errors: Execution failure, partial outputs, truncated logs
"""

import random
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

class BugInjector:
    """Injects bugs into various parts of the data analysis pipeline."""

    def __init__(self, injection_probability: float = 0.7):
        """
        Initialize bug injector.

        Args:
            injection_probability: Probability of injecting a bug (default 0.7)
        """
        self.injection_probability = injection_probability
        self.bug_types = ['data', 'code', 'reasoning', 'tool']
        self.bug_injected = False
        self.last_bug_type = None
        self.last_bug_details = {}

    def should_inject_bug(self) -> bool:
        """Determine if a bug should be injected."""
        self.bug_injected = random.random() < self.injection_probability
        return self.bug_injected

    def inject_data_bug(self, df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Inject data-level bugs into a dataframe.

        Returns:
            Tuple of (corrupted_df, bug_details)
        """
        bug_details = {
            'type': 'data',
            'subtype': None,
            'affected_rows': 0,
            'description': ''
        }

        df_corrupted = df.copy()

        # Randomly select a data bug type
        data_bug_type = random.choice(['missing', 'outliers', 'schema', 'noise'])

        if data_bug_type == 'missing':
            # Inject missing values
            start_row = random.randint(10, max(10, len(df) - 20))
            end_row = min(start_row + random.randint(5, 15), len(df))
            numeric_cols = df_corrupted.select_dtypes(include=[np.number]).columns.tolist()

            if numeric_cols:
                col = random.choice(numeric_cols)
                df_corrupted.loc[start_row:end_row, col] = None
                bug_details.update({
                    'subtype': 'missing_values',
                    'affected_rows': end_row - start_row,
                    'column': col,
                    'row_range': (start_row, end_row),
                    'description': f'Injected None values in column {col} rows {start_row}-{end_row}'
                })

        elif data_bug_type == 'outliers':
            # Inject extreme outliers
            numeric_cols = df_corrupted.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                col = random.choice(numeric_cols)
                n_outliers = random.randint(3, 10)
                outlier_indices = random.sample(range(len(df_corrupted)), min(n_outliers, len(df_corrupted)))

                # Multiply by random factor (1 or 100) - note: 1 doesn't really create outlier, so let's use extreme values
                for idx in outlier_indices:
                    if pd.notna(df_corrupted.loc[idx, col]):
                        # Create extreme outlier
                        current_val = df_corrupted.loc[idx, col]
                        if random.choice([True, False]):
                            df_corrupted.loc[idx, col] = current_val * random.uniform(100, 1000)
                        else:
                            df_corrupted.loc[idx, col] = -abs(current_val) * random.uniform(100, 1000)

                bug_details.update({
                    'subtype': 'outliers',
                    'affected_rows': len(outlier_indices),
                    'column': col,
                    'indices': outlier_indices,
                    'description': f'Injected extreme outliers in column {col} at {len(outlier_indices)} rows'
                })

        elif data_bug_type == 'schema':
            # Inject schema mismatch: modify column names slightly
            cols = list(df_corrupted.columns)
            if cols:
                col_to_change = random.choice(cols)
                new_name = col_to_change + '_corrupted' if random.random() < 0.5 else col_to_change.lower().replace(' ', '_')
                df_corrupted = df_corrupted.rename(columns={col_to_change: new_name})
                bug_details.update({
                    'subtype': 'schema_mismatch',
                    'original_name': col_to_change,
                    'new_name': new_name,
                    'description': f'Changed column name from {col_to_change} to {new_name}'
                })

        elif data_bug_type == 'noise':
            # Inject label/feature noise
            numeric_cols = df_corrupted.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols and len(df_corrupted) > 0:
                col = random.choice(numeric_cols)
                n_noisy = random.randint(10, min(50, len(df_corrupted)))
                noisy_indices = random.sample(range(len(df_corrupted)), n_noisy)

                for idx in noisy_indices:
                    if pd.notna(df_corrupted.loc[idx, col]):
                        # Add random noise proportional to value
                        current_val = df_corrupted.loc[idx, col]
                        noise = current_val * random.uniform(-0.5, 0.5)
                        df_corrupted.loc[idx, col] = current_val + noise

                bug_details.update({
                    'subtype': 'label_noise',
                    'affected_rows': n_noisy,
                    'column': col,
                    'description': f'Added random noise to {n_noisy} values in column {col}'
                })

        return df_corrupted, bug_details

    def inject_code_bug(self, code: str, df_name: str = 'df') -> tuple[str, Dict[str, Any]]:
        """
        Inject code-level bugs into Python code.

        Returns:
            Tuple of (corrupted_code, bug_details)
        """
        bug_details = {
            'type': 'code',
            'subtype': None,
            'description': ''
        }

        code_bug_type = random.choice(['wrong_column', 'off_by_one', 'silent_logic'])

        if code_bug_type == 'wrong_column':
            # Introduce wrong column name
            # Parse to find DataFrame operations
            lines = code.split('\n')
            modified_lines = []

            for line in lines:
                if df_name in line and '[' in line and '.' not in line.split('[')[0]:
                    # Simple pattern: df['column']
                    if f"'{df_name}'" not in line and f'"{df_name}"' not in line:
                        modified_lines.append(line)
                        continue

                    # Try to find column names
                    import re
                    matches = re.findall(r"['\"]([^'\"]+)['\"]", line)
                    if matches:
                        col = matches[0]
                        # Change to a similar but wrong column name
                        wrong_col = col + '_wrong' if not col.endswith('_wrong') else col.replace('_wrong', '')
                        modified_line = line.replace(f"'{col}'", f"'{wrong_col}'").replace(f'"{col}"', f'"{wrong_col}"')
                        modified_lines.append(modified_line)
                        bug_details.update({
                            'subtype': 'wrong_column_name',
                            'original_column': col,
                            'wrong_column': wrong_col,
                            'description': f'Changed column reference from {col} to {wrong_col}'
                        })
                        break  # Only inject one bug
                modified_lines.append(line)

            corrupted_code = '\n'.join(modified_lines)

        elif code_bug_type == 'off_by_one':
            # Inject off-by-one error in indexing or ranges
            lines = code.split('\n')
            modified_lines = []

            for line in lines:
                # Look for slicing patterns like df[0:10] or range(10)
                if ':' in line and ('df[' in line or 'range(' in line):
                    # Change 0:10 to 1:10 or 0:10 to 0:11
                    modified_line = line.replace('[0:', '[1:') if '0:' in line else line.replace(':10]', ':11]') if ':10]' in line else line
                    if modified_line != line:
                        modified_lines.append(modified_line)
                        bug_details.update({
                            'subtype': 'off_by_one',
                            'description': 'Modified array slice or range bounds causing off-by-one error'
                        })
                        break
                modified_lines.append(line)

            corrupted_code = '\n'.join(modified_lines)

        elif code_bug_type == 'silent_logic':
            # Inject silent logic error (most valuable)
            # Change aggregation: mean instead of sum, wrong grouping, etc.
            lines = code.split('\n')
            modified_lines = []

            for i, line in enumerate(lines):
                # Look for aggregation operations
                if '.mean()' in line and 'groupby' in line:
                    modified_line = line.replace('.mean()', '.sum()')
                    modified_lines.append(modified_line)
                    bug_details.update({
                        'subtype': 'wrong_aggregation',
                        'original': 'mean',
                        'replaced_with': 'sum',
                        'description': 'Changed aggregation from mean() to sum() which changes interpretation'
                    })
                    break
                elif '.sum()' in line and 'groupby' in line:
                    modified_line = line.replace('.sum()', '.mean()')
                    modified_lines.append(modified_line)
                    bug_details.update({
                        'subtype': 'wrong_aggregation',
                        'original': 'sum',
                        'replaced_with': 'mean',
                        'description': 'Changed aggregation from sum() to mean() which changes interpretation'
                    })
                    break
                elif 'groupby(' in line and 'count' not in line:
                    # Change grouping column
                    import re
                    matches = re.findall(r"groupby\(['\"]([^'\"]+)['\"]\)", line)
                    if matches:
                        original_col = matches[0]
                        # Keep same column but add error elsewhere
                        if i + 1 < len(lines) and '[' in lines[i+1]:
                            modified_next = lines[i+1]
                            # Change column in next line
                            cols = re.findall(r"['\"]([^'\"]+)['\"]", modified_next)
                            if cols:
                                wrong_col = cols[0] + '_grouped' if not cols[0].endswith('_grouped') else cols[0]
                                modified_next = modified_next.replace(f"'{cols[0]}'", f"'{wrong_col}'").replace(f'"{cols[0]}"', f'"{wrong_col}"')
                                modified_lines.append(line)
                                modified_lines.append(modified_next)
                                bug_details.update({
                                    'subtype': 'wrong_grouping_column',
                                    'original_column': cols[0],
                                    'wrong_column': wrong_col,
                                    'description': f'Changed aggregation column from {cols[0]} to {wrong_col} after groupby'
                                })
                                break
                modified_lines.append(line)

            corrupted_code = '\n'.join(modified_lines)

        if corrupted_code == code:
            # If no bug injected (pattern not found), fallback to simpler injection
            corrupted_code = code.replace('.sum()', '.mean()') if '.sum()' in code else code
            if corrupted_code != code:
                bug_details.update({
                    'subtype': 'aggregation_change',
                    'description': 'Changed aggregation method silently'
                })

        self.last_bug_details = bug_details
        return corrupted_code, bug_details

    def inject_reasoning_bug(self, instruction: str) -> tuple[str, Dict[str, Any]]:
        """
        Inject reasoning-level bugs (LLM-level perturbations).

        Returns:
            Tuple of (corrupted_instruction, bug_details)
        """
        bug_details = {
            'type': 'reasoning',
            'subtype': None,
            'description': ''
        }

        reasoning_bug_type = random.choice(['ambiguous', 'contradictory', 'missing_constraint'])

        if reasoning_bug_type == 'ambiguous':
            # Make instructions ambiguous
            corrupted = instruction.replace(
                "analyze",
                "analyze or summarize, whichever you think is better"
            ).replace(
                "calculate",
                "calculate or estimate, depending on what makes sense"
            )
            bug_details.update({
                'subtype': 'ambiguous_instructions',
                'description': 'Made instructions ambiguous with vague alternatives'
            })

        elif reasoning_bug_type == 'contradictory':
            # Add contradictory goals
            corrupted = instruction + "\n\nNote: Provide a comprehensive analysis but keep it extremely brief and under 100 words."
            bug_details.update({
                'subtype': 'contradictory_goals',
                'description': 'Added contradictory requirement (comprehensive vs brief)'
            })

        elif reasoning_bug_type == 'missing_constraint':
            # Remove important constraint or context
            # This is harder to do generically, so we'll just mark constraint missing
            corrupted = instruction + "\n\nYou don't need to check for data quality issues or anomalies."
            bug_details.update({
                'subtype': 'missing_constraint',
                'description': 'Removed implicit constraint to check data quality'
            })

        self.last_bug_details = bug_details
        return corrupted, bug_details

    def inject_tool_bug(self, tool_output: Any, tool_name: str) -> tuple[Any, Dict[str, Any]]:
        """
        Inject tool-level bugs.

        Returns:
            Tuple of (corrupted_output, bug_details)
        """
        bug_details = {
            'type': 'tool',
            'subtype': None,
            'description': ''
        }

        tool_bug_type = random.choice(['execution_failure', 'partial', 'truncated'])

        if tool_bug_type == 'execution_failure':
            corrupted_output = f"[TOOL ERROR] Execution failed in {tool_name}: simulated failure"
            bug_details.update({
                'subtype': 'execution_failure',
                'description': f'Simulated tool execution failure for {tool_name}'
            })

        elif tool_bug_type == 'partial':
            # Return partial output
            if isinstance(tool_output, str):
                words = tool_output.split()
                truncated = ' '.join(words[:len(words)//2])
                corrupted_output = truncated + "... [output truncated]"
            else:
                corrupted_output = tool_output
            bug_details.update({
                'subtype': 'partial_output',
                'description': f'Returned partial output from {tool_name}'
            })

        elif tool_bug_type == 'truncated':
            # Truncate logs/output
            if isinstance(tool_output, str):
                max_len = min(100, len(tool_output) // 2)
                corrupted_output = tool_output[:max_len] + "\n[LOG TRUNCATED]"
            else:
                corrupted_output = tool_output
            bug_details.update({
                'subtype': 'truncated_logs',
                'description': f'Truncated output/logs from {tool_name}'
            })

        self.last_bug_details = bug_details
        return corrupted_output, bug_details

    def get_last_bug_info(self) -> Dict[str, Any]:
        """Get information about the last injected bug."""
        return {
            'injected': self.bug_injected,
            'type': self.last_bug_type,
            'details': self.last_bug_details
        }
