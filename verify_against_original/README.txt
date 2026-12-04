How I checked my port against the original telemanom code.

Needs a copy of the original files in ../ref/telemanom/ (errors.py, detector.py)
and: pip install more_itertools

    compare.py          errors.py process_batches vs my detect_anomalies,
                        300 synthetic channels -> 300/300 identical sequences
    score_compare.py    detector.py evaluate_sequences vs my score,
                        2000 random cases -> 2000/2000 identical
    windows_compare.py  channel.py shape_data vs my windows -> identical X and y

One patch to the original: np.delete(E_seq, i_to_remove) passes float indices,
which current numpy rejects (old numpy accepted them). I cast to int, in both
the reference copy and my port.
