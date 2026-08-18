from src.ingestion.file_detector import detect_file_type

def test_detect_csv():
    assert detect_file_type("sales.csv") == "csv"

def test_detect_excel():
    assert detect_file_type("sales.xlsx") == "excel"
