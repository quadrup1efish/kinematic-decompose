"""Fetch only the Wiersma tables bracketing the requested redshift."""

from functools import lru_cache
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

LOCAL_COOLING_TABLE_DIR = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'kinematic-decompose' / 'wiersma'
_BASE = ('https://raw.githubusercontent.com/quadrup1efish/kinematic-decompose/'
         'b37cb40ea51b6040493a4c5b660758b449e7609e/src/kinematic_decompose/analysis/data/wiersma/')
SHA256 = {
    'z_0.000.hdf5': '02aba3e1a696f415c627eeb24b05bed2c6de7e2137158525fc590e822e5b31f0',
    'z_0.049.hdf5': '757820d933619b56275033670903d90e98ff4b0e7cbfc308ff1383fef36ac896',
    'z_0.101.hdf5': '122c3d8673ed931fd4e32926fad6542a7e2431c701afc607dcc66645308a6c5b',
    'z_0.155.hdf5': '0b6335a1f28f383dd5755449b276a75d636c3936664db9134e6832c6f1586799',
    'z_0.211.hdf5': '4bb5f7c5a5a5cbb9c9525e9fe0e2325dc46fd4a0c4dc8302363612a03fbba500',
    'z_0.271.hdf5': '3575cac43637564bc0c2f24aa6efd00f16a0a5a462fb514bad5820fb3d6d898d',
    'z_0.333.hdf5': 'be9ea164bfd076eff42340bb80ce5e954916391066b7f085411f77a9823b9241',
    'z_0.399.hdf5': 'cc59081b3396a0d8ac3961bb3c88d9f47dc411d3ccc00d3840aa831003930e8d',
    'z_0.468.hdf5': '4e92cac209b162fd9a46061abc601c8f04f6225035db413a31641584179e7a43',
    'z_0.540.hdf5': 'fa691d54a2d0c1035de1ffd916c8e13c5a7b488714ef1d4d1a310499b3d5a2fb',
    'z_0.615.hdf5': '5fd90ecdab57704b8aa66050de31c4e542dab40c5c368e936487e6cb41812300',
    'z_0.695.hdf5': '2fb1052a6894774b9768abf7584d18da4aab25626c4bb581d07079d8bff88df1',
    'z_0.778.hdf5': 'bef3a98b80af86c3f1a4eb9830d07b7dbd4168c864a0a327208a2e96204f332d',
    'z_0.865.hdf5': 'be0e8dfe79d5dc306a3795059862d06213afc1b1f6045c3b1759235bf3e397df',
    'z_0.957.hdf5': '0963dfe71f9abc4028b96b3d3c66548cf5b46deb45305504f56094fcf6340b6b',
    'z_1.053.hdf5': 'a663b9ace62e0b13b650751ead950be9a57a9070aa5c620484f6ad7fd26153f5',
    'z_1.154.hdf5': '06dba8fdd52c3f8fbc659819b145641199a00e224ae8f9c6a4958efb20b5abe1',
    'z_1.259.hdf5': '2a68abae44b724940b71d31c5a36c29c768071ddec9548f2d6de850f53e149f8',
    'z_1.370.hdf5': '87c636956a4a5d4a50f310a9c50fe7dbb150cb144a8fcef6bae909556c15de79',
    'z_1.487.hdf5': 'cb40ffeb1252b7d4433df20f3a4d48a05923fc456f1983a3fc735f99e230a88d',
    'z_1.609.hdf5': '8411dd34e9e2f99a5d3172b3109985ff70760972257d9ef1b38e19a443a0cf46',
    'z_1.737.hdf5': 'ff38a9f52367f7c5068abf59ca30ed1c790ad0ae7441f1b7da61ea3ac6e8c40f',
    'z_1.871.hdf5': '8057da07d0858330103cda908322644a0085ef5af11c9b3c53e98543d3434719',
    'z_2.013.hdf5': '9055491fe1622db2c3a871878bdaebe0652bfdd9b1d5156685d857907e206a9f',
    'z_2.160.hdf5': 'f8a5ae96266a032e398e4727b9b20126daa2b8a493017ac2a04cd345252a4dec',
    'z_2.316.hdf5': 'b14eba5fc9c94a8be04e98b52aef8d21112caf02e1e8e65fead80a43dc5f7773',
    'z_2.479.hdf5': '0853ec194a2f19eb34dc274f22466397e150ed717bb27515f3cb31b80f6e79e7',
    'z_2.649.hdf5': '2181ec9851cf232a43df106ade90f7f2c76737009e60f0b0b6704e3dbdae3cfd',
    'z_2.829.hdf5': 'a6a3ddc6cd6f3a5c99b5855b308cb91ab61d9e9c5868f6b07a7dfb1e21196c86',
    'z_3.017.hdf5': '1ce6dae84a62d81ceee5cd784fc9b919e58c03da0b47bd90ce72fc0d822ccfd8',
    'z_3.214.hdf5': 'fd64a6b040ef0fae90b4fb9e364e6c3a18d54381448836345859fd814bab5ffe',
    'z_3.421.hdf5': '3e41a439581b769f2ced22fd3b7f2377d8f7624e1c130375661a57f380b03aea',
    'z_3.638.hdf5': '7b633b0e7c0aff233e2ab5c169208e7a1f8d9161e94b3e79dc810f10466663cf',
    'z_3.866.hdf5': '3be9d4372c7c36453ccdda721d71680b5346b1ba87fa2794a0a138e7365d4cc3',
    'z_4.105.hdf5': 'b85fccb29eaf7d68f97a4c38ad69b0e898cd7848fa8d1cddf27b6f887747485e',
    'z_4.356.hdf5': '06c93fd42adc5c2167343dbe010c2505afbb55943f0efa7216dff117e94f50f2',
    'z_4.619.hdf5': '6054c3664237639ccd2b01351d216b79dd0b64e342b8f9a16d0fb1bc1847923a',
    'z_4.895.hdf5': 'c04bd12df8b30965b6b85a5e79f49617579c398e222f15ace537ba330e66f1ec',
    'z_5.184.hdf5': '40d3926f913ae4190fa96dfcfb02b0f4758d3e566dc8ba805b92d460eb71ba92',
    'z_5.488.hdf5': 'b4e60419e3004a33399298623129b4530ea3f381d394e86cd72d27ee60fbc083',
    'z_5.807.hdf5': '369745a0e00d6831c89c9f710eccd790e338c230af074ac43a3b17d2a12ccf2e',
    'z_6.141.hdf5': 'e9318bf1a881ae1c894a0279f23670b707ab9a0d829af1d2b0be795f5245baa8',
    'z_6.492.hdf5': '9f8a5ecf5a9022526b083e4307f5456f9c81881db02e29cc658aab256dbc6f46',
    'z_6.859.hdf5': '3a45917a58beb753cefef97bd57eadcb39a7a9fa7ce3b7a2fb30cfd2542a48e5',
    'z_7.246.hdf5': 'ca1d35ee877ed0908bc0a368be57a710cacf75644e18a86e8c245bdb10561c6e',
    'z_7.650.hdf5': '68fc8c8ad0656f47555e36b07e62305479e7356b50a9d7508e7e243e444afc5f',
    'z_8.075.hdf5': '5a82503cf1f2ff2615169fedaa77693dbbc5a66d12b991f661d314430e4e9c4f',
    'z_8.521.hdf5': '9d34d994bf007c30bebeb170f679e6b172da5c2bd92676aaea57250b3255a443',
    'z_8.989.hdf5': 'd87de4fbe4cf1bbdc4d1b8abb57c9591af72956d5cf63535e240ed9cbaec177f',
}


@lru_cache(maxsize=128)
def _digest(path, inode, size, mtime_ns):
    # Reuse verification across galaxies until the file changes.
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def ensure_table(path):
    expected = SHA256[path.name]
    try:
        stat = path.stat()
    except FileNotFoundError:
        pass
    else:
        if _digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns) == expected:
            return

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with urlopen(_BASE + path.name, timeout=60) as response, tmp.open('wb') as out:
            out.write(response.read(8 * 1024 * 1024))  # Each pinned file is under 5 MiB.
        with tmp.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != expected:
                raise OSError('SHA-256 mismatch')
        tmp.replace(path)
    except OSError as exc:
        raise OSError(f'Cannot cache {path.name}: {exc}; supply cooling_table_dir for offline use') from exc
    finally:
        tmp.unlink(missing_ok=True)
