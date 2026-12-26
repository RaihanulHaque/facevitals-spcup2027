# Adding data and updating the model

## Add a new hospital dataset

No Python is needed.

1. Ask the hospital for one table (CSV) with one row per video, plus the videos. Each row needs the video file name, a patient ID, HR and SpO2. Readings saved **throughout** each video are much better than one number.
2. Upload it to Kaggle as a **private** dataset, or keep it on disk.
3. Copy `src/fv2/configs/TEMPLATE.toml` to `src/fv2/configs/<new_name>.toml` and fill in the column names. Write the ethics approval in `approval`; private data is refused without it.
4. Check it. This prints totals and warnings only:

   ```bash
   PYTHONPATH=src python -m fv2.kaggle check <new_name>
   ```

5. Extract the signals (use `scripts/check_dataset.py` and `scripts/extract.py` for data on disk):

   ```bash
   PYTHONPATH=src python -m fv2.kaggle extract <new_name>
   ```

   Then copy `kmodal_outputs/fv2-extract-<new-name>/cache/<new_name>` into `cache/`.

6. Make the shared file, then send it to the team privately:

   ```bash
   python scripts/preprocess.py <new_name>
   ```

**Give every delivery its own name** (`city_2027_01`, `city_2027_03`), even from the same hospital. Person codes are numbered inside one delivery, so files must not be added to an old one; the code refuses if they are. If a patient may appear in two deliveries, ask the hospital, because the code cannot see that they are the same person.

## Update the model

```bash
python scripts/train.py --data hospital <new_name> --update
```

- `--update` starts from the version in use and adjusts it. Leave it out to train from the beginning.
- Every run is saved as a new version in `trained/`. Nothing is overwritten.
- A new version goes into use only if it beats the current one on the same validation people.
- People are divided into train, validation and test by a fixed rule, so adding data never moves a test person into training.
- `--final` also scores the test people. Use it rarely: choosing models by their test score makes that score worthless.

See all versions, or go back to an old one:

```bash
python scripts/train.py --list
```

```bash
python scripts/train.py --use v001
```

## Add a new kind of model

Write a class with `fit`, `predict`, `save` and `load` in `src/fv2/models.py`, put `@register("name")` above it, and train with `--model name`. If its input changes, also change its `features` name, so old and new models are not mixed up.

`cache/`, `shared/` and `trained/` are ignored by git. Models trained on private data must not be committed.
