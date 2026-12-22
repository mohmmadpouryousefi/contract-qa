from contract_qa.names import clean_parties, contract_ref


def test_keeps_two_names_in_order():
    raw = 'PivX Corporation ("PivX"); Detto Technologies (the "Detto")'
    assert clean_parties(raw) == ["PivX Corporation", "Detto Technologies"]


def test_drops_combinations_of_listed_parties():
    raw = 'Howmedica Ostenonics Corp. ("Stryker"); Conformis, Inc. ("Conformis"); Stryker and Conformis'
    assert clean_parties(raw) == ["Howmedica Ostenonics Corp.", "Conformis, Inc."]


def test_keeps_names_that_contain_and():
    raw = 'The Babcock and Wilcox Company ("B&W"); Babcock and Wilcox Enterprises, Inc. ("BWE")'
    assert clean_parties(raw) == ["The Babcock and Wilcox Company", "Babcock and Wilcox Enterprises, Inc."]


def test_drops_placeholders_and_role_words():
    assert clean_parties('[] ("Franchisee"); [] ("Member")') == []
    assert clean_parties('Lucid Inc.; [*] ("Distributor")') == ["Lucid Inc."]
    assert clean_parties('Pretzel Time, Inc. ("Pretzel Time"); Franchisee ("Franchisee")') == ["Pretzel Time, Inc."]
    raw = ('Reynolds Group Holdings Inc. ("RGHI"); Reynolds Consumer Products Inc. ("RCPI"); Each Party or any of '
           'its Affiliates providing services hereunder ("Service Provider")')
    assert clean_parties(raw) == ["Reynolds Group Holdings Inc.", "Reynolds Consumer Products Inc."]


def test_deduplicates():
    raw = 'BorrowMoney.com, inc. ("BMI"); JVLS, LLC ("JVLS"); BorrowMoney.com, inc.; JVLS, LLC'
    assert clean_parties(raw) == ["BorrowMoney.com, inc.", "JVLS, LLC"]


def test_unwraps_labels_in_parentheses():
    raw = '(Dragon Systems, Inc. ("Dragon Systems"); Modus Media International ("MMI")'
    assert clean_parties(raw) == ["Dragon Systems, Inc.", "Modus Media International"]


def test_typos_stay_as_labelled():
    assert clean_parties('Kriomic, Inc ("Kriomic"); Gianluca Rotino') == ["Kriomic, Inc", "Gianluca Rotino"]


def test_contract_ref():
    assert contract_ref("SUPPLY AGREEMENT", ["A Inc.", "B LLC"]) == "the SUPPLY AGREEMENT between A Inc. and B LLC"
    assert contract_ref("ENDORSEMENT", ["Thrivent"]) == "the ENDORSEMENT of Thrivent"
    assert contract_ref("X", []) is None
