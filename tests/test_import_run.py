import zipfile
import pytest
from import_run import install, digest, NAME


def test_invalid_checksum(tmp_path):
    path=tmp_path/"export.zip"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError,match="Empreinte"):
        install(path,"0"*64,tmp_path)


def test_unsafe_path(tmp_path):
    (tmp_path/"artifacts").mkdir()
    path=tmp_path/"export.zip"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr(NAME+"/../../evil",b"x")
    with pytest.raises(ValueError,match="Chemin"):
        install(path,digest(path),tmp_path)
    assert not (tmp_path/"artifacts/evil").exists()
