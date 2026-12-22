#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pslog.py - run logging shared by the psokinv python tools.

Each tool creates a RunLog next to its main output. Key run parameters,
phase timings and fit summaries are written to BOTH the console and the
log file, so the console window always shows when each phase started
and how long it took.
"""
import datetime
import logging
import os
import sys
import time


class RunLog:
    """Console + file logger with a run header and phase timings."""

    def __init__(self, prog, logfile):
        self.prog = prog
        self.logfile = os.path.abspath(logfile)
        self.t0 = time.time()
        parent = os.path.dirname(self.logfile)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        logger = logging.getLogger('%s(%s)' % (prog, self.logfile))
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for h in list(logger.handlers):
            logger.removeHandler(h)
        fh = logging.FileHandler(self.logfile, mode='a', encoding='utf-8')
        fh.setFormatter(logging.Formatter('%(asctime)s  %(name)s  %(msg)s',
                                            datefmt='%Y-%m-%d %H:%M:%S'))
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter('[%(asctime)s] %(msg)s',
                                          datefmt='%H:%M:%S'))
        logger.addHandler(fh)
        logger.addHandler(ch)
        self._log = logger

    def info(self, msg, *args):
        """Log one line to console + file.

        The %-interpolation is done here (not left to the logging
        formatter) so the output is identical on every runtime.
        """
        if args:
            try:
                msg = msg % args
            except TypeError:
                pass
        self._log.info(msg)

    def header(self, argv, **params):
        """Log the run header: program, start time, command line and the
        key=value run parameters supplied as kwargs."""
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.info('=== %s started at %s ===', self.prog, now)
        self.info('command : %s', ' '.join(str(a) for a in argv))
        for k in sorted(params):
            self.info('param   : %-14s = %s', k, params[k])

    def phase(self, msg):
        """Log a phase-completion message with elapsed seconds."""
        self.info('%s (elapsed %.1f s)', msg, time.time() - self.t0)

    def fit_table(self, title, rows):
        """Log a pre-formatted fit/residual table (list of lines)."""
        self.info('%s', title)
        for line in rows:
            self.info('%s', line)

    def close(self, status='finished'):
        """Log the run footer with total elapsed time."""
        self.info('=== %s %s, total %.1f s ===', self.prog, status,
                  time.time() - self.t0)
