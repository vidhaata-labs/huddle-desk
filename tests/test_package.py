def test_package_imports_with_version():
    import huddle_desk

    assert huddle_desk.__version__ == "0.1.0"
