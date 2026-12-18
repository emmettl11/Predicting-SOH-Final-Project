def main():
    from pathlib import Path

    code = Path("train_windows_balanced.py").read_text()

    code = code.replace(
        "count = len(data) - 109",
        "count = len(data) - window - 9"
    )

    code = code.replace(
        "range(100, len(data)-9)",
        "range(window, len(data)-9)"
    )

    code = code.replace(
        'Path("balanced_window_results")',
        'Path("full_history_results")'
    )

    assert "count = len(data) - window - 9" in code
    assert "range(window, len(data)-9)" in code
    assert 'Path("full_history_results")' in code

    Path("train_full_history.py").write_text(code)
    print("New training script created successfully.")

if __name__ == "__main__":
    main()
