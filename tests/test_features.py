from phishdetect.features import FEATURE_NAMES, extract_features, red_flags, shannon_entropy


def test_all_features_present():
    f = extract_features("https://www.google.com/search?q=java")
    assert list(f.keys()) == FEATURE_NAMES


def test_https_and_basic_counts():
    f = extract_features("https://www.google.com/search?q=java")
    assert f["uses_https"] == 1
    assert f["has_ip_host"] == 0
    assert f["num_question_marks"] == 1
    assert f["num_equals"] == 1
    assert f["tld_length"] == 3


def test_ip_host_detected():
    f = extract_features("http://192.168.10.5/paypal/login.php")
    assert f["has_ip_host"] == 1
    assert f["uses_https"] == 0
    assert f["suspicious_word_count"] >= 1


def test_url_without_scheme_is_parsed():
    f = extract_features("paypal.com.verify-account.xyz/login")
    assert f["hostname_length"] == len("paypal.com.verify-account.xyz")
    assert f["num_subdomains"] == 2


def test_shortener_punycode_and_at_sign():
    assert extract_features("https://bit.ly/3abcd")["is_shortener"] == 1
    assert extract_features("http://xn--pypal-4ve.com")["has_punycode"] == 1
    assert extract_features("http://google.com@evil.com")["num_at"] == 1


def test_double_slash_redirect():
    assert extract_features("http://site.com//http://evil.com")["has_double_slash_redirect"] == 1
    assert extract_features("https://site.com/a/b")["has_double_slash_redirect"] == 0


def test_bad_port_does_not_crash():
    f = extract_features("http://example.com:abc/path")
    assert f["has_port"] == 1


def test_empty_url_does_not_crash():
    f = extract_features("")
    assert f["url_length"] == 0


def test_entropy():
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert abs(shannon_entropy("ab") - 1.0) < 1e-9


def test_red_flags():
    flags = red_flags("http://192.168.1.1/login")
    assert any("IP address" in f for f in flags)
    assert any("HTTPS" in f for f in flags)
    assert red_flags("https://www.google.com") == []
