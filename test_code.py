"""Unit tests for code.py"""

import unittest
from unittest.mock import Mock, patch
from code import parse_numbered_subquestions, decomposer, parse_subq_runnable


class TestDecomposer(unittest.TestCase):
    """Tests for the question decomposer."""
    
    @patch('code.model')
    def test_decomposer_returns_at_most_3_subquestions(self, mock_model):
        """Test that the decomposer returns at most 3 sub-questions."""
        # Mock the model response
        mock_response = Mock()
        mock_response.content = "1. First sub-question\n2. Second sub-question\n3. Third sub-question"
        mock_model.invoke.return_value = mock_response
        
        # Execute the decomposition pipeline
        result = decomposer.invoke({"question": "Test question"})
        subquestions = parse_subq_runnable.invoke(result)
        
        # Verify we have at most 3 sub-questions
        self.assertLessEqual(len(subquestions), 3, 
                            f"The decomposer should return at most 3 sub-questions, but returned {len(subquestions)}")
    
    def test_decomposer_with_2_subquestions(self):
        """Test with 2 sub-questions."""
        mock_response = Mock()
        mock_response.content = "1. Question one\n2. Question two"
        
        subquestions = parse_numbered_subquestions(mock_response)
        
        self.assertLessEqual(len(subquestions), 3)
        self.assertEqual(len(subquestions), 2)
    
    def test_decomposer_with_1_subquestion(self):
        """Test with 1 sub-question."""
        mock_response = Mock()
        mock_response.content = "1. Single question"
        
        subquestions = parse_numbered_subquestions(mock_response)
        
        self.assertLessEqual(len(subquestions), 3)
        self.assertEqual(len(subquestions), 1)
    
    def test_decomposer_fallback(self):
        """Test the fallback when no sub-question is detected."""
        mock_response = Mock()
        mock_response.content = "Response without formatting"
        
        subquestions = parse_numbered_subquestions(mock_response)
        
        # The fallback should treat the whole text as one sub-question
        self.assertGreater(len(subquestions), 0)
        self.assertLessEqual(len(subquestions), 3)


if __name__ == "__main__":
    unittest.main()
