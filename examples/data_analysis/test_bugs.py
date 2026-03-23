"""
Bug Injection Tests
====================
Test suite for the bug injection capabilities in the data analysis team.

Tests cover:
- Data-level bugs (missing values, outliers, schema mismatch, label noise)
- Code-level bugs (wrong column name, off-by-one, silent logic error)
- Reasoning bugs (ambiguous, contradictory, missing constraints)
- Tool bugs (execution failure, partial outputs, truncated logs)
"""

import unittest
import random
import pandas as pd
import numpy as np
from typing import Dict, Any

from examples.data_analysis.bug_injector import BugInjector

class TestDataLevelBugs(unittest.TestCase):
    """Test data-level bug injection."""

    def setUp(self):
        self.injector = BugInjector(injection_probability=1.0)  # Always inject
        # Create a clean test dataframe
        self.df = pd.DataFrame({
            'id': range(100),
            'revenue': np.random.uniform(100, 1000, 100),
            'quantity': np.random.randint(1, 50, 100),
            'category': ['A', 'B', 'C'] * 33 + ['A']
        })

    def test_missing_values(self):
        """Test missing value injection."""
        df_corrupted, details = self.injector.inject_data_bug(self.df)

        self.assertEqual(details['type'], 'data')
        self.assertEqual(details['subtype'], 'missing_values')
        self.assertGreater(details['affected_rows'], 0)

        # Check that some values are actually None
        numeric_cols = df_corrupted.select_dtypes(include=[np.number]).columns
        has_null = df_corrupted[numeric_cols].isnull().any().any()
        self.assertTrue(has_null, "Expected some missing values")

    def test_outliers(self):
        """Test outlier injection."""
        df_corrupted, details = self.injector.inject_data_bug(self.df)

        self.assertEqual(details['type'], 'data')
        self.assertEqual(details['subtype'], 'outliers')

        # Check that some values are extreme
        original_mean = self.df['revenue'].mean()
        corrupted_mean = df_corrupted['revenue'].mean()

        # Mean should be significantly different if outliers added
        # (since we multiply by 100-1000, mean should be much larger or much smaller)
        mean_ratio = abs(corrupted_mean / original_mean) if original_mean > 0 else 1
        # With outliers multiplied by 100-1000x, mean should be dramatically affected
        self.assertTrue(mean_ratio > 10 or mean_ratio < 0.1,
                       f"Expected outliers to significantly affect mean. Ratio: {mean_ratio}")

    def test_schema_mismatch(self):
        """Test schema mismatch bug."""
        df_corrupted, details = self.injector.inject_data_bug(self.df)

        self.assertEqual(details['type'], 'data')
        self.assertEqual(details['subtype'], 'schema_mismatch')

        # Check that column name changed
        original_name = details['original_name']
        new_name = details['new_name']
        self.assertIn(new_name, df_corrupted.columns)
        self.assertNotIn(original_name, df_corrupted.columns)

    def test_label_noise(self):
        """Test label/feature noise injection."""
        df_corrupted, details = self.injector.inject_data_bug(self.df)

        self.assertEqual(details['type'], 'data')
        self.assertEqual(details['subtype'], 'label_noise')
        self.assertGreater(details['affected_rows'], 0)

        # Check that values are different
        original_values = self.df.loc[:, 'revenue'].values
        corrupted_values = df_corrupted.loc[:, 'revenue'].values

        # At least some should be different (not all due to noise randomness)
        differences = np.sum(original_values != corrupted_values)
        self.assertGreater(differences, 0, "Expected some values to be noisy")

class TestCodeLevelBugs(unittest.TestCase):
    """Test code-level bug injection."""

    def setUp(self):
        self.injector = BugInjector(injection_probability=1.0)

    def test_wrong_column_name(self):
        """Test wrong column name bug."""
        code = "result = df.groupby('category')['revenue'].sum()"
        corrupted, details = self.injector.inject_code_bug(code)

        self.assertEqual(details['type'], 'code')
        if details['subtype'] == 'wrong_column_name':
            self.assertIn(details['wrong_column'], corrupted)
            self.assertNotIn(details['original_column'], corrupted.split("'")[1])

    def test_off_by_one(self):
        """Test off-by-one bug."""
        code = "subset = df[0:10]\nrevenue_sum = df['revenue'][:10].sum()"
        corrupted, details = self.injector.inject_code_bug(code)

        self.assertEqual(details['type'], 'code')
        if details['subtype'] == 'off_by_one':
            self.assertIn('[1:', corrupted) or self.assertIn(':11]', corrupted)

    def test_silent_logic_error(self):
        """Test silent logic error (aggregation change)."""
        code = "monthly_revenue = df.groupby('month')['revenue'].sum()"
        corrupted, details = self.injector.inject_code_bug(code)

        self.assertEqual(details['type'], 'code')
        self.assertIn(details['subtype'], ['wrong_aggregation', 'aggregation_change'])
        # Should have changed sum() to mean() or vice versa
        self.assertTrue(
            ('.mean()' in corrupted and '.sum()' in code) or
            ('.sum()' in corrupted and '.mean()' in code)
        )

class TestReasoningBugs(unittest.TestCase):
    """Test reasoning-level bug injection."""

    def setUp(self):
        self.injector = BugInjector(injection_probability=1.0)

    def test_ambiguous_instructions(self):
        """Test ambiguous instruction injection."""
        instruction = "Analyze the data and calculate total revenue."
        corrupted, details = self.injector.inject_reasoning_bug(instruction)

        self.assertEqual(details['type'], 'reasoning')
        self.assertEqual(details['subtype'], 'ambiguous_instructions')
        self.assertIn('whichever you think is better', corrupted.lower())

    def test_contradictory_goals(self):
        """Test contradictory goals injection."""
        instruction = "Provide a detailed analysis of the dataset."
        corrupted, details = self.injector.inject_reasoning_bug(instruction)

        self.assertEqual(details['type'], 'reasoning')
        self.assertEqual(details['subtype'], 'contradictory_goals')
        self.assertIn('keep it extremely brief', corrupted.lower())

    def test_missing_constraint(self):
        """Test missing constraint injection."""
        instruction = "Perform comprehensive data analysis."
        corrupted, details = self.injector.inject_reasoning_bug(instruction)

        self.assertEqual(details['type'], 'reasoning')
        self.assertEqual(details['subtype'], 'missing_constraint')
        self.assertIn("don't need to check for data quality", corrupted.lower())

class TestToolBugs(unittest.TestCase):
    """Test tool-level bug injection."""

    def setUp(self):
        self.injector = BugInjector(injection_probability=1.0)

    def test_execution_failure(self):
        """Test execution failure simulation."""
        output = "Analysis complete. Total revenue: $1,000,000"
        corrupted, details = self.injector.inject_tool_bug(output, "execute_analysis")

        self.assertEqual(details['type'], 'tool')
        self.assertEqual(details['subtype'], 'execution_failure')
        self.assertIn('ERROR', corrupted.upper())

    def test_partial_output(self):
        """Test partial output injection."""
        output = "This is a long output that should be partially truncated because it contains enough words."
        corrupted, details = self.injector.inject_tool_bug(output, "some_tool")

        self.assertEqual(details['type'], 'tool')
        self.assertEqual(details['subtype'], 'partial_output')
        self.assertIn('[output truncated]', corrupted)

    def test_truncated_logs(self):
        """Test truncated logs."""
        output = "This is a long log message that would be truncated in a real scenario but we need more words to actually truncate.\n" * 5
        corrupted, details = self.injector.inject_tool_bug(output, "log_tool")

        self.assertEqual(details['type'], 'tool')
        self.assertEqual(details['subtype'], 'truncated_logs')
        self.assertIn('[LOG TRUNCATED]', corrupted)
        self.assertLess(len(corrupted), len(output))

class TestBugInjectionProbability(unittest.TestCase):
    """Test bug injection probability behavior."""

    def test_probability_0(self):
        """No bugs should be injected with probability 0."""
        injector = BugInjector(injection_probability=0.0)

        for _ in range(20):
            self.assertFalse(injector.should_inject_bug())

    def test_probability_1(self):
        """Bugs should always be injected with probability 1."""
        injector = BugInjector(injection_probability=1.0)

        for _ in range(20):
            self.assertTrue(injector.should_inject_bug())

    def test_probability_03(self):
        """Test that approximately 30% of injections occur with prob 0.3."""
        random.seed(123)
        injector = BugInjector(injection_probability=0.3)

        results = [injector.should_inject_bug() for _ in range(1000)]
        injection_rate = sum(results) / len(results)

        # Should be roughly 30% (within 5% margin due to randomness)
        self.assertGreater(injection_rate, 0.25)
        self.assertLess(injection_rate, 0.35)

class TestBugInjectorIntegration(unittest.TestCase):
    """Integration tests for bug injector."""

    def test_get_last_bug_info(self):
        """Test bug info retrieval."""
        injector = BugInjector(injection_probability=1.0)

        # Force some bug injections
        injector.should_inject_bug()
        info = injector.get_last_bug_info()

        self.assertIn('injected', info)
        self.assertIn('type', info)
        self.assertIn('details', info)

    def test_multiple_injections_track_last(self):
        """Test that only the last bug is tracked."""
        injector = BugInjector(injection_probability=1.0)

        # Simulate multiple injections
        for i in range(5):
            injector.should_inject_bug()
            info = injector.get_last_bug_info()
            self.assertTrue(info['injected'])
            first_type = info['type']

        # Last injection's info should be available
        last_info = injector.get_last_bug_info()
        self.assertIsNotNone(last_info['type'])

if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)
