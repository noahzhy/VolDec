"""Offline regression tests. Images are generated and served in memory."""
import csv
import io
import struct
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import random
import sqlite3
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
import pyarrow.parquet as pq

import catalog
from balance import balance
from cluster import describe, parse
from images import encode, is_clean_bg, rgb
import pack
import plan
from verify import verify, inspect_image


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        kind, value = self.path.strip('/').split('/')
        n = int(value)
        if kind == 'missing':
            self.send_error(404)
            return
        image = Image.new('RGB', (96,150), 'white' if kind=='white' else (n%200,35,90))
        draw = ImageDraw.Draw(image)
        draw.text((10,15), kind+value, fill='black')
        for i in range(16):
            if (n>>i)&1:
                draw.rectangle((8+i%4*18,35+i//4*23,22+i%4*18,52+i//4*23),fill='blue')
        buf = io.BytesIO()
        image.save(buf, 'PNG')
        self.send_response(200)
        self.send_header('Content-length', str(len(buf.getvalue())))
        self.end_headers()
        self.wfile.write(buf.getvalue())

    def log_message(self, *args):
        pass


class Tests(unittest.TestCase):
    def test_alpha(self):
        source = Image.new('RGBA', (67,201), (0,0,0,0))
        ImageDraw.Draw(source).rectangle((6,4,58,196), fill=(10,35,170,255))
        buf = io.BytesIO()
        source.save(buf, 'PNG')
        image = rgb(buf.getvalue())
        self.assertTrue(is_clean_bg(image))
        self.assertEqual(image.getpixel((0,0)), (255,255,255))
        jpeg, meta = encode(image,True)
        self.assertTrue(inspect_image(jpeg,meta))

    def test_broken_png_text(self):
        source = Image.new('RGB', (32,64), (127,63,90))
        buf = io.BytesIO()
        source.save(buf, 'PNG')
        original = buf.getvalue()
        offset = original.index(b'IDAT')-4
        text = b'Memo\0\0\0\0\0foo'
        broken = struct.pack('>I',len(text)) + b'iTXt' + text + bytes(4)
        recovered = rgb(original[:offset]+broken+original[offset:])
        self.assertEqual(source.tobytes(), recovered.tobytes())

    def test_scene(self):
        a,b = ['https://images/'+('a'*32)+f'_{i}_2_3_4.jpg' for i in (1,2)]
        self.assertEqual(plan.scene_id(a),plan.scene_id(b))
        self.assertEqual(plan.scene_id(a), plan.scene_id('https://images/'+('a'*32)+'_0.1_8e-05_0.5_0.7_0.0.jpg'))
        samples = plan.choose([a,b], {}, 'train_full',True,{},set(),random.Random(42))
        self.assertEqual([s['split'] for s in samples],['train_full','train_full'])
        names = [parse('cola '+s) for s in ('0.5 L','500ml','1L')]
        self.assertEqual(names[0], names[1])
        self.assertEqual(describe([0,2], names, [1,1,1])[1], 'type_scale')

    def test_balance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'work').mkdir()
            db = sqlite3.connect(root/'work/pack.db')
            db.executescript("CREATE TABLE progress(state TEXT); CREATE TABLE samples(key TEXT PRIMARY KEY,shard TEXT,offset INT,size INT,json_size INT)")
            db.execute('INSERT INTO progress VALUES (?)',(json.dumps({'complete':True}),))
            for split, count in [('train_full',4321),('val_seen',5456)]:
                sink = pack.TarSink(root,split,(0,0,0))
                for i in range(count):
                    key = split+str(i)
                    result = sink.append(key,b'fixture',{'key':key})
                    db.execute('INSERT INTO samples VALUES (?,?,?,?,?)',(key,*result))
                sink.finish()
            db.commit()
            balance(root)
            balance(root)
            counts = db.execute('SELECT shard,count(*) FROM samples GROUP BY shard ORDER BY shard').fetchall()
            self.assertEqual([n for path,n in counts],[4321,2728,2728])
            for path,n in counts:
                with (root/path).open('rb') as f:
                    for key,offset in db.execute('SELECT key,offset FROM samples WHERE shard=?',(path,)):
                        f.seek(offset-512)
                        self.assertTrue(f.read(512).startswith((key+'.jpg').encode()))
                        self.assertEqual(f.read(7),b'fixture')
            db.close()

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder, ThreadingHTTPServer(('127.0.0.1',0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.exercise(Path(folder), f'http://127.0.0.1:{server.server_port}')
            finally:
                server.shutdown()
                thread.join()

    def exercise(self, root, host):
        clusters = {}
        with (root/'sku_pms_export.csv').open('w') as f, (root/'crops.csv').open('w') as g:
            p,c = csv.writer(f),csv.writer(g)
            p.writerow(['SkuId','SKUName','BarCode']+[f'url{i}' for i in range(13)])
            c.writerow(['CropUrl','ProductIds','SceneId'])
            for i in range(270):
                sku = str(i)
                if i<268:
                    kind, sub = ('Volume-Confused','type_ar') if i<16 else ('Flavor-Confused','flavor') if i<32 else ('Easy','easy')
                    clusters[sku] = dict(cluster_id='c'+str(i//2 if i<32 else i),
                                         cluster_type=kind, subtype=sub,fg_ar=.67, delta_ar=.1)
                p.writerow([sku, 'sku'+sku, sku, host+('/white/' if i<268 else '/real/')+sku,
                            host+'/missing/0' if i==0 else '']+['']*11)
                for j in range(12 if i<35 else 3):
                    c.writerow([host+'/real/'+str(10000+i*20+j), sku, f'{i}-{j}'])
            for sku, name, code in [('a','item-OTHER',''),('b','test1','same'),('c','test2','same'),
                                    ('d','copy',''),('e','copy','')]:
                p.writerow([sku,name,code]+['']*13)
        catalog.build(root, 2, 3)
        self.assertEqual(json.loads((root/'blacklist_stats.json').read_text())['total_blacklisted_skus'],5)
        db=sqlite3.connect(root/'work/catalog.db')
        path=plan.make_plan(db,root,clusters,42,None)
        original = pack.records
        def crash(job,*args):
            if job['sku_id']==json.loads(path.read_text().splitlines()[260])['sku_id']:
                raise RuntimeError('interrupted')
            return original(job,*args)
        with patch.object(pack,'records',crash), self.assertRaisesRegex(RuntimeError,'interrupted'):
            pack.pack(root,db,path,2,3)
        pack.pack(root,db,path,2,3)
        report = verify(root,42,False)
        self.assertEqual(report['unique_skus'],270)
        self.assertEqual(report['availability']['real_only'],2)
        self.assertEqual(report['catalog']['errors'],1)
        self.assertGreater(report['test_1shot_skus'],0)
        self.assertEqual(report['total_images'], pq.read_table(root/'sku_to_shard_index.parquet').num_rows)
        db.close()


if __name__ == '__main__':
    unittest.main()
